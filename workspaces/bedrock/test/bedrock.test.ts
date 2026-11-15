import { createServer, type IncomingHttpHeaders, type ServerHttp2Stream } from 'node:http2';
import type { AddressInfo } from 'node:net';
import { crc32 } from 'node:zlib';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, DeveloperError, envSource, registry, Sealed } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmTimeoutError,
  LlmUnavailableError,
  llms,
  type LlmChatRequest,
  type LlmChatResponse,
  type LlmChunk,
  type LlmTool,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { testTool } from '@leyyo/core/testing';
import {
  bedrock,
  LLM_BEDROCK_CONFIG,
  LlmBedrock,
  LlmBedrockConfig,
  type LlmBedrockOptions,
} from '@leyyo/llm-bedrock';

// Runs against Bedrock when LLM_BEDROCK_REGION is set, with the credentials of
// LLM_BEDROCK_ACCESS_KEY_ID and _SECRET_ACCESS_KEY or of the AWS SDK's default chain; skipped
// otherwise.
const env = testTool.envOf('LLM_BEDROCK');

describe.skipIf(env['region'] === undefined)('[2] the shared suite on Amazon Bedrock', () => {
  llmSuite(2, {
    attach: (name) =>
      LlmBedrock.create(name)
        .configure({
          model: env['model'] ?? 'amazon.nova-micro-v1:0',
          embeddingModel: env['embeddingModel'] ?? 'amazon.titan-embed-text-v2:0',
          region: env['region'],
          accessKeyId: env['accessKeyId'],
          secretAccessKey: env['secretAccessKey'],
          sessionToken: env['sessionToken'],
        })
        .attach(),
  });
});

const WEATHER: LlmTool = {
  name: 'get_weather',
  description: 'The weather of a city',
  parameters: { type: 'object', properties: { city: { type: 'string' } } },
};

/** One message of the AWS event-stream format: an event of `type` with a JSON payload. */
const frameOf = (type: string, payload: unknown): Buffer => {
  const headers = Buffer.concat(
    [
      [':message-type', 'event'],
      [':event-type', type],
      [':content-type', 'application/json'],
    ].map(([name = '', value = '']) => {
      const head = Buffer.alloc(1);
      head.writeUInt8(name.length);
      const length = Buffer.alloc(2);
      length.writeUInt16BE(value.length);
      return Buffer.concat([head, Buffer.from(name), Buffer.from([7]), length, Buffer.from(value)]);
    }),
  );
  const body = Buffer.from(JSON.stringify(payload));
  const prelude = Buffer.alloc(8);
  prelude.writeUInt32BE(12 + headers.length + body.length + 4, 0);
  prelude.writeUInt32BE(headers.length, 4);
  const preludeCrc = Buffer.alloc(4);
  preludeCrc.writeUInt32BE(crc32(prelude));
  const message = Buffer.concat([prelude, preludeCrc, headers, body]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(message));
  return Buffer.concat([message, crc]);
};

/** The operations whose requests to a stalling model (`stall-*`) were closed, in order. */
const closed: string[] = [];

/** The answer of the fake Bedrock to a request. */
const answer = (stream: ServerHttp2Stream, path: string, body: Record<string, unknown>): void => {
  const [, , id = '', op = ''] = path.split('/').map((s) => decodeURIComponent(s));
  const start = Buffer.concat([
    frameOf('messageStart', { role: 'assistant' }),
    frameOf('contentBlockDelta', { contentBlockIndex: 0, delta: { text: 'Hel' } }),
  ]);
  if (id.startsWith('stall-')) {
    // The headers, then nothing more: a server that stalls (a stream after its first text).
    stream.on('close', () => {
      closed.push(op);
    });
    if (op === 'converse-stream') {
      stream.respond({ ':status': 200, 'content-type': 'application/vnd.amazon.eventstream' });
      stream.write(start);
    } else {
      stream.respond({ ':status': 200, 'content-type': 'application/json' });
    }
    return;
  }
  if (id === 'cut' && op === 'converse-stream') {
    // The body ends before messageStop: a proxy closed it halfway.
    stream.respond({ ':status': 200, 'content-type': 'application/vnd.amazon.eventstream' });
    stream.end(start);
    return;
  }
  const failure = /^fail-(\w+)-(\d+)$/.exec(id);
  if (failure !== null) {
    stream.respond({
      ':status': Number(failure[2]),
      'content-type': 'application/json',
      'x-amzn-errortype': failure[1] ?? '',
    });
    stream.end(JSON.stringify({ message: 'refused' }));
    return;
  }
  if (op === 'converse-stream' && id.startsWith('anthropic.')) {
    stream.respond({ ':status': 200, 'content-type': 'application/vnd.amazon.eventstream' });
    stream.end(
      Buffer.concat([
        frameOf('messageStart', { role: 'assistant' }),
        frameOf('contentBlockDelta', {
          contentBlockIndex: 0,
          delta: { reasoningContent: { text: 'Hm' } },
        }),
        frameOf('contentBlockDelta', {
          contentBlockIndex: 0,
          delta: { reasoningContent: { signature: 'sig-1' } },
        }),
        frameOf('contentBlockStop', { contentBlockIndex: 0 }),
        frameOf('contentBlockDelta', { contentBlockIndex: 1, delta: { text: 'Ok' } }),
        frameOf('contentBlockStop', { contentBlockIndex: 1 }),
        frameOf('messageStop', { stopReason: 'end_turn' }),
        frameOf('metadata', {
          usage: { inputTokens: 2, outputTokens: 4, totalTokens: 9, cacheReadInputTokens: 3 },
          metrics: { latencyMs: 1 },
        }),
      ]),
    );
    return;
  }
  if (op === 'converse-stream') {
    stream.respond({ ':status': 200, 'content-type': 'application/vnd.amazon.eventstream' });
    stream.end(
      Buffer.concat([
        frameOf('messageStart', { role: 'assistant' }),
        frameOf('contentBlockDelta', { contentBlockIndex: 0, delta: { text: 'one ' } }),
        frameOf('contentBlockDelta', { contentBlockIndex: 0, delta: { text: 'two' } }),
        frameOf('contentBlockStop', { contentBlockIndex: 0 }),
        frameOf('contentBlockStart', {
          contentBlockIndex: 1,
          start: { toolUse: { toolUseId: 'tooluse_1', name: 'get_weather' } },
        }),
        frameOf('contentBlockDelta', {
          contentBlockIndex: 1,
          delta: { toolUse: { input: '{"city":' } },
        }),
        frameOf('contentBlockDelta', {
          contentBlockIndex: 1,
          delta: { toolUse: { input: '"Paris"}' } },
        }),
        frameOf('contentBlockStop', { contentBlockIndex: 1 }),
        frameOf('messageStop', { stopReason: 'tool_use' }),
        frameOf('metadata', {
          usage: { inputTokens: 7, outputTokens: 4, totalTokens: 11 },
          metrics: { latencyMs: 1 },
        }),
      ]),
    );
    return;
  }
  stream.respond({ ':status': 200, 'content-type': 'application/json' });
  if (op === 'invoke') {
    const texts = body['texts'];
    if (Array.isArray(texts)) {
      const vectors = texts.map((_, index) => [index, 1]);
      stream.end(JSON.stringify({ embeddings: id.includes('v4') ? { float: vectors } : vectors }));
    } else {
      const text = typeof body['inputText'] === 'string' ? body['inputText'] : '';
      stream.end(JSON.stringify({ embedding: [text.length, 0.5], inputTextTokenCount: 2 }));
    }
    return;
  }
  if (id.startsWith('anthropic.')) {
    stream.end(
      JSON.stringify({
        output: {
          message: {
            role: 'assistant',
            content: [
              { reasoningContent: { reasoningText: { text: 'Think', signature: 'sig-1' } } },
              { reasoningContent: { redactedContent: Buffer.from('enc').toString('base64') } },
              { text: 'Done' },
            ],
          },
        },
        stopReason: 'end_turn',
        usage: {
          inputTokens: 2,
          outputTokens: 3,
          totalTokens: 10,
          cacheReadInputTokens: 4,
          cacheWriteInputTokens: 1,
        },
        metrics: { latencyMs: 1 },
      }),
    );
    return;
  }
  const toolConfig = body['toolConfig'] as { toolChoice?: unknown } | undefined;
  const content =
    toolConfig?.toolChoice === undefined
      ? [{ text: body['outputConfig'] === undefined ? 'pong' : '{"city":"Paris"}' }]
      : [
          { text: 'Let me look.' },
          { toolUse: { toolUseId: 'tooluse_2', name: 'get_weather', input: { city: 'Paris' } } },
        ];
  const stopReasons: Record<string, string> = {
    'model-long': 'max_tokens',
    'model-filtered': 'guardrail_intervened',
    'model-odd': 'malformed_model_output',
  };
  stream.end(
    JSON.stringify({
      output: { message: { role: 'assistant', content } },
      stopReason:
        toolConfig?.toolChoice === undefined ? (stopReasons[id] ?? 'end_turn') : 'tool_use',
      usage: { inputTokens: 5, outputTokens: 3, totalTokens: 8 },
      metrics: { latencyMs: 1 },
    }),
  );
};

describe('[3.1] Amazon Bedrock', () => {
  const bodies: Record<string, unknown>[] = [];
  let server: ReturnType<typeof createServer>;
  let url = '';

  beforeAll(async () => {
    server = createServer();
    server.on('stream', (stream: ServerHttp2Stream, headers: IncomingHttpHeaders) => {
      let text = '';
      stream.on('data', (chunk: Buffer) => {
        text += chunk.toString();
      });
      stream.on('end', () => {
        const body = (text === '' ? {} : JSON.parse(text)) as Record<string, unknown>;
        bodies.push(body);
        answer(stream, headers[':path'] ?? '', body);
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    url = `http://127.0.0.1:${String((server.address() as AddressInfo).port)}`;
  });

  afterAll(async () => {
    await new Promise((resolve) => server.close(resolve));
  });

  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
  });

  /** An open model on the fake Bedrock, or on another endpoint. */
  const opened = async (
    name: string,
    options: Partial<LlmBedrockOptions> = {},
    library: Partial<bedrock.BedrockRuntimeClientConfig> = {},
  ): Promise<LlmBedrock> => {
    const llm = LlmBedrock.create(name)
      .configure({
        model: 'model-a',
        embeddingModel: 'amazon.titan-embed-text-v2:0',
        region: 'us-east-1',
        endpoint: url,
        accessKeyId: 'test',
        secretAccessKey: 'test',
        ...options,
      })
      .native({ maxAttempts: 1, ...library })
      .attach();
    await llm.connect();
    return llm;
  };

  it('[3.1.1] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = await opened('missing', { endpoint: 'http://127.0.0.1:1' });
    expect(llm.native).toBeInstanceOf(bedrock.BedrockRuntimeClient);
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hello' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
    await llm.close();
    expect(llm.isConnected).toBe(false);
  });

  it('[3.1.2] maps the errors by their name, their code and their status', async () => {
    const llm = await opened('errors');
    const of = (name: string, status?: number, code?: string): unknown =>
      llm.mapError({
        name,
        ...(code === undefined ? {} : { code }),
        ...(status === undefined ? {} : { $metadata: { httpStatusCode: status } }),
      });
    expect(of('ThrottlingException', 429)).toBeInstanceOf(LlmQuotaError);
    expect(of('ServiceQuotaExceededException', 400)).toBeInstanceOf(LlmQuotaError);
    expect(of('AccessDeniedException', 403)).toBeInstanceOf(LlmAuthenticationError);
    expect(of('ExpiredTokenException', 400)).toBeInstanceOf(LlmAuthenticationError);
    expect(of('CredentialsProviderError')).toBeInstanceOf(LlmAuthenticationError);
    expect(of('ValidationException', 400)).toBeInstanceOf(LlmRequestError);
    expect(of('ResourceNotFoundException', 404)).toBeInstanceOf(LlmRequestError);
    expect(of('ModelNotReadyException', 429)).toBeInstanceOf(LlmUnavailableError);
    expect(of('InternalServerException', 500)).toBeInstanceOf(LlmUnavailableError);
    expect(of('TimeoutError')).toBeInstanceOf(LlmTimeoutError);
    expect(of('ModelTimeoutException', 408)).toBeInstanceOf(LlmTimeoutError);
    expect(of('Error', undefined, 'ECONNREFUSED')).toBeInstanceOf(LlmUnavailableError);
    expect(of('Other', 401)).toBeInstanceOf(LlmAuthenticationError);
    expect(of('Other', 429)).toBeInstanceOf(LlmQuotaError);
    expect(of('Other', 422)).toBeInstanceOf(LlmRequestError);
    expect(of('Other', 502)).toBeInstanceOf(LlmUnavailableError);
    expect(of('Other', 409)).toBeInstanceOf(LlmProviderError);
    expect(of('Other')).toBeInstanceOf(LlmProviderError);
    expect(llm.mapError('text')).toBeInstanceOf(LlmProviderError);
    // The SDK's own exceptions, parsed from the answer of the server.
    await expect(
      llm.chat({
        model: 'fail-ValidationException-400',
        messages: [{ role: 'user', content: 'x' }],
      }),
    ).rejects.toThrow(LlmRequestError);
    await expect(
      llm.chat({
        model: 'fail-ThrottlingException-429',
        messages: [{ role: 'user', content: 'x' }],
      }),
    ).rejects.toThrow(LlmQuotaError);
  });

  it('[3.1.3] ping resolves the credentials or the token', async () => {
    await (await opened('ping')).ping();
    await (await opened('token', { apiKey: 'key' })).ping();
    const broken = await opened(
      'broken',
      { accessKeyId: undefined, secretAccessKey: undefined },
      {
        credentials: () =>
          Promise.reject(Object.assign(new Error('none'), { name: 'CredentialsProviderError' })),
      },
    );
    await expect(broken.ping()).rejects.toThrow(LlmAuthenticationError);
  });

  it('[3.1.4] sends a Converse request and reads its answer', async () => {
    const llm = await opened('chat');
    const response = await llm.chat({
      system: 'Be short.',
      messages: [{ role: 'user', content: 'Ping' }],
      maxTokens: 20,
      temperature: 0.5,
      topP: 0.9,
      stop: ['END'],
    });
    expect(response).toMatchObject({
      model: 'model-a',
      text: 'pong',
      finish: 'stop',
      usage: { inputTokens: 5, outputTokens: 3 },
    });
    expect(bodies.at(-1)).toEqual({
      messages: [{ role: 'user', content: [{ text: 'Ping' }] }],
      system: [{ text: 'Be short.' }],
      inferenceConfig: { maxTokens: 20, temperature: 0.5, topP: 0.9, stopSequences: ['END'] },
    });
    const finishOf = async (id: string): Promise<string> =>
      (await llm.chat({ model: id, messages: [{ role: 'user', content: 'x' }] })).finish;
    expect(await finishOf('model-long')).toBe('length');
    expect(await finishOf('model-filtered')).toBe('content-filter');
    expect(await finishOf('model-odd')).toBe('other');
  });

  it('[3.1.5] maps tools, tool choices, tool results and images', async () => {
    const llm = await opened('tools');
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Weather?' },
            { type: 'image', mediaType: 'image/png', data: Buffer.from('png').toString('base64') },
          ],
        },
      ],
      tools: [WEATHER, { name: 'noop', description: 'Nothing' }],
      toolChoice: 'required',
    });
    expect(response.finish).toBe('tool-calls');
    expect(response.text).toBe('Let me look.');
    expect(response.toolCalls).toEqual([
      { id: 'tooluse_2', name: 'get_weather', input: { city: 'Paris' } },
    ]);
    const sent = bodies.at(-1) as {
      messages: { content: unknown[] }[];
      toolConfig: { tools: unknown[]; toolChoice: unknown };
    };
    expect(sent.messages[0]?.content[1]).toEqual({
      image: { format: 'png', source: { bytes: Buffer.from('png').toString('base64') } },
    });
    expect(sent.toolConfig.toolChoice).toEqual({ any: {} });
    expect(sent.toolConfig.tools[1]).toEqual({
      toolSpec: {
        name: 'noop',
        description: 'Nothing',
        inputSchema: { json: { type: 'object', properties: {} } },
      },
    });
    const choiceOf = async (toolChoice: 'auto' | { name: string }): Promise<unknown> => {
      await llm.chat({ messages: [{ role: 'user', content: 'x' }], tools: [WEATHER], toolChoice });
      return (bodies.at(-1) as { toolConfig: { toolChoice: unknown } }).toolConfig.toolChoice;
    };
    expect(await choiceOf('auto')).toEqual({ auto: {} });
    expect(await choiceOf({ name: 'get_weather' })).toEqual({ tool: { name: 'get_weather' } });

    // `none` without tool blocks sends no tools; with them, the tools without a choice.
    await llm.chat({
      messages: [{ role: 'user', content: 'x' }],
      tools: [WEATHER],
      toolChoice: 'none',
    });
    expect(bodies.at(-1)?.['toolConfig']).toBeUndefined();
    await llm.chat({
      messages: [
        { role: 'user', content: 'Weather?' },
        response.message,
        {
          role: 'tool',
          content: [
            {
              type: 'tool-result',
              id: 'tooluse_2',
              name: 'get_weather',
              output: 'down',
              isError: true,
            },
          ],
        },
        { role: 'user', content: 'And now?' },
      ],
      tools: [WEATHER],
      toolChoice: 'none',
    });
    const last = bodies.at(-1) as { messages: unknown[]; toolConfig: Record<string, unknown> };
    expect(last.toolConfig['toolChoice']).toBeUndefined();
    expect(last.messages).toEqual([
      { role: 'user', content: [{ text: 'Weather?' }] },
      {
        role: 'assistant',
        content: [
          { text: 'Let me look.' },
          { toolUse: { toolUseId: 'tooluse_2', name: 'get_weather', input: { city: 'Paris' } } },
        ],
      },
      {
        role: 'user',
        content: [
          { toolResult: { toolUseId: 'tooluse_2', content: [{ text: 'down' }], status: 'error' } },
          { text: 'And now?' },
        ],
      },
    ]);
    await expect(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'image', mediaType: 'image/bmp', data: 'AA==' }] },
        ],
      }),
    ).rejects.toThrow(LlmRequestError);
  });

  it('[3.1.6] asks for structured output with the native JSON schema format', async () => {
    const llm = await opened('output');
    const schema = { type: 'object', properties: { city: { type: 'string' } } };
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'Paris' }],
      output: { name: 'place', schema },
    });
    expect(response.output).toEqual({ city: 'Paris' });
    expect(bodies.at(-1)?.['outputConfig']).toEqual({
      textFormat: {
        type: 'json_schema',
        structure: { jsonSchema: { name: 'place', schema: JSON.stringify(schema) } },
      },
    });
  });

  it('[3.1.7] streams text, then the whole answer with its tool calls', async () => {
    const llm = await opened('stream');
    const texts: string[] = [];
    let done: LlmChatResponse | undefined;
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Count' }],
      tools: [WEATHER],
    })) {
      if (chunk.type === 'text') {
        texts.push(chunk.text);
      } else if (chunk.type === 'done') {
        done = chunk.response;
      }
    }
    expect(texts).toEqual(['one ', 'two']);
    expect(done).toMatchObject({
      model: 'model-a',
      text: 'one two',
      finish: 'tool-calls',
      toolCalls: [{ id: 'tooluse_1', name: 'get_weather', input: { city: 'Paris' } }],
      usage: { inputTokens: 7, outputTokens: 4 },
    });
  });

  it('[3.1.8] embeds with Titan per text and with Cohere in batches', async () => {
    const llm = await opened('embed');
    const titan = await llm.embed({ inputs: ['ab', 'abc'], dimensions: 256 });
    expect(titan).toEqual({
      model: 'amazon.titan-embed-text-v2:0',
      vectors: [
        [2, 0.5],
        [3, 0.5],
      ],
      inputTokens: 4,
    });
    expect(bodies.at(-1)).toEqual({ inputText: 'abc', normalize: true, dimensions: 256 });
    await llm.embed({ model: 'amazon.titan-embed-text-v1', inputs: ['a'] });
    expect(bodies.at(-1)).toEqual({ inputText: 'a' });
    const inputs = Array.from({ length: 100 }, (_, index) => `text ${String(index)}`);
    const cohere = await llm.embed({ model: 'cohere.embed-english-v3', inputs });
    expect(cohere.vectors).toHaveLength(100);
    expect(cohere.vectors[96]).toEqual([0, 1]);
    expect(cohere.inputTokens).toBe(0);
    expect(bodies.at(-1)).toEqual({ texts: inputs.slice(96), input_type: 'search_document' });
    const v4 = await llm.embed({ model: 'cohere.embed-v4:0', inputs: ['a', 'b'], dimensions: 2 });
    expect(v4.vectors).toEqual([
      [0, 1],
      [1, 1],
    ]);
    expect(bodies.at(-1)).toEqual({
      texts: ['a', 'b'],
      input_type: 'search_document',
      output_dimension: 2,
    });
    await expect(llm.embed({ model: 'other.embed', inputs: ['a'] })).rejects.toThrow(
      LlmRequestError,
    );
  });

  it('[3.1.9] reads LLM_BEDROCK_* and AWS_REGION; credentials need both keys', async () => {
    vi.stubEnv('AWS_REGION', 'eu-central-1');
    vi.stubEnv('LLM_BEDROCK_ACCESS_KEY_ID', 'AKIDTEST');
    vi.stubEnv('LLM_BEDROCK_SECRET_ACCESS_KEY', 'secret');
    vi.stubEnv('LLM_BEDROCK_MODEL', 'amazon.nova-lite-v1:0');
    const llm = LlmBedrock.create().configure(LLM_BEDROCK_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(llm.$leyyo.options()).toMatchObject({
      region: 'eu-central-1',
      accessKeyId: 'AKIDTEST',
      secretAccessKey: 'secret',
      model: 'amazon.nova-lite-v1:0',
    });
    await llm.connect();
    expect(await llm.native.config.region()).toBe('eu-central-1');
    expect(await llm.native.config.credentials()).toMatchObject({ accessKeyId: 'AKIDTEST' });
    await llm.close();
    const partial = LlmBedrock.create('partial')
      .configure({ region: 'us-east-1', accessKeyId: 'AKIDTEST' })
      .attach();
    const error = await testTool.rejectionOf(partial.connect());
    expect((error as DeveloperError).code).toBe('leyyo.llm.bedrock.partial-credentials');
  });

  it('[3.1.10] sends documents; refuses images by URL and documents of other types', async () => {
    const llm = await opened('documents');
    await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Read' },
            { type: 'file', mediaType: 'application/pdf', data: 'JVBE', name: 'report.v2.pdf' },
            {
              type: 'file',
              mediaType: 'text/markdown',
              data: Buffer.from('# A').toString('base64'),
            },
          ],
        },
      ],
    });
    expect(bodies.at(-1)?.['messages']).toEqual([
      {
        role: 'user',
        content: [
          { text: 'Read' },
          { document: { format: 'pdf', name: 'report-v2-pdf', source: { bytes: 'JVBE' } } },
          {
            document: {
              format: 'md',
              name: 'document-3',
              source: { bytes: Buffer.from('# A').toString('base64') },
            },
          },
        ],
      },
    ]);
    const refused = async (part: unknown): Promise<unknown> =>
      testTool.rejectionOf(
        llm.chat({ messages: [{ role: 'user', content: [part] }] } as LlmChatRequest),
      );
    expect(await refused({ type: 'image', url: 'https://example.com/a.png' })).toBeInstanceOf(
      DeveloperError,
    );
    expect(
      await refused({ type: 'file', mediaType: 'application/zip', data: 'UEs=' }),
    ).toBeInstanceOf(DeveloperError);
  });

  it('[3.1.11] thinking of the Anthropic models, signed reasoning back, the cache points', async () => {
    const llm = await opened('thinking', { model: 'anthropic.claude-x' }, { maxAttempts: 3 });
    const response = await llm.chat({
      system: 'Be short.',
      messages: [
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: 'Hello' },
        { role: 'user', content: 'Sure?' },
      ],
      tools: [WEATHER],
      toolChoice: 'auto',
      reasoning: { effort: 'low' },
      promptCache: true,
    });
    expect(response).toMatchObject({
      reasoning: 'Think',
      text: 'Done',
      usage: { inputTokens: 7, outputTokens: 3, cachedInputTokens: 4, cacheWriteTokens: 1 },
    });
    expect(response.message.content).toEqual([
      { type: 'reasoning', text: 'Think', signature: 'sig-1' },
      { type: 'reasoning', text: '', data: Buffer.from('enc').toString('base64') },
      { type: 'text', text: 'Done' },
    ]);
    const body = bodies.at(-1) ?? {};
    expect(body['additionalModelRequestFields']).toEqual({
      thinking: { type: 'enabled', budget_tokens: 1024 },
    });
    expect(body['inferenceConfig']).toEqual({ maxTokens: 1024 + 4096 });
    expect(body['system']).toEqual([{ text: 'Be short.' }, { cachePoint: { type: 'default' } }]);
    expect((body['toolConfig'] as { tools: unknown[] }).tools.at(-1)).toEqual({
      cachePoint: { type: 'default' },
    });
    expect((body['messages'] as { content: unknown[] }[])[1]?.content).toEqual([
      { text: 'Hello' },
      { cachePoint: { type: 'default' } },
    ]);
    await llm.chat({
      messages: [
        { role: 'user', content: 'Hi' },
        response.message,
        { role: 'user', content: 'Why?' },
      ],
      reasoning: { budgetTokens: 2000 },
      maxTokens: 3000,
    });
    expect((bodies.at(-1)?.['messages'] as { content: unknown[] }[])[1]?.content).toEqual([
      { reasoningContent: { reasoningText: { text: 'Think', signature: 'sig-1' } } },
      { reasoningContent: { redactedContent: Buffer.from('enc').toString('base64') } },
      { text: 'Done' },
    ]);
    expect(bodies.at(-1)?.['inferenceConfig']).toEqual({ maxTokens: 3000 });
    const other = await opened('other-model');
    await expect(
      other.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: {} }),
    ).rejects.toThrow(LlmRequestError);
  });

  it('[3.1.12] a stream gives the reasoning chunks; maxRetries is maxAttempts', async () => {
    const llm = await opened('thinking-stream', { model: 'anthropic.claude-x' });
    const chunks: LlmChunk[] = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    expect(chunks.slice(0, 2)).toEqual([
      { type: 'reasoning', text: 'Hm' },
      { type: 'text', text: 'Ok' },
    ]);
    expect(chunks.at(-1)).toMatchObject({
      type: 'done',
      response: {
        message: {
          content: [
            { type: 'reasoning', text: 'Hm', signature: 'sig-1' },
            { type: 'text', text: 'Ok' },
          ],
        },
        usage: { inputTokens: 5, outputTokens: 4, cachedInputTokens: 3 },
      },
    });
    const retrying = LlmBedrock.create('retrying')
      .configure({ model: 'm', region: 'us-east-1', endpoint: url, maxRetries: 4 })
      .attach();
    await retrying.connect();
    expect(await retrying.native.config.maxAttempts()).toBe(5);
  });

  it('[3.1.13] sends recordings as audio blocks, inline only', async () => {
    const llm = await opened('audio');
    expect(llm.hasAudioUrls).toBe(false);
    await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Hear' },
            { type: 'audio', mediaType: 'audio/mpeg', data: 'SUQz' },
            { type: 'audio', mediaType: 'audio/x-m4a', data: 'AAAA' },
          ],
        },
      ],
    });
    expect(bodies.at(-1)?.['messages']).toEqual([
      {
        role: 'user',
        content: [
          { text: 'Hear' },
          { audio: { format: 'mp3', source: { bytes: 'SUQz' } } },
          { audio: { format: 'm4a', source: { bytes: 'AAAA' } } },
        ],
      },
    ]);
    const refused = async (part: unknown): Promise<unknown> =>
      testTool.rejectionOf(
        llm.chat({ messages: [{ role: 'user', content: [part] }] } as LlmChatRequest),
      );
    expect(
      await refused({ type: 'audio', mediaType: 'audio/mpeg', url: 'https://example.com/a.mp3' }),
    ).toBeInstanceOf(DeveloperError);
    expect(await refused({ type: 'audio', mediaType: 'audio/aiff', data: 'AAAA' })).toBeInstanceOf(
      DeveloperError,
    );
  });

  it('[3.1.14] a stream that ends without messageStop is cut, never a finished answer', async () => {
    const llm = await opened('cut', { model: 'cut' });
    const chunks: unknown[] = [];
    const cut = await testTool.rejectionOf(
      (async () => {
        for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
          chunks.push(chunk);
        }
      })(),
    );
    expect(chunks).toEqual([{ type: 'text', text: 'Hel' }]);
    expect(cut).toBeInstanceOf(LlmProviderError);
    expect((cut as LlmProviderError).params).toMatchObject({ op: 'stream', reason: 'truncated' });
  });

  it('[3.1.15] a server that stalls after its headers times out and sees the request closed; so does a stream the caller leaves', async () => {
    const llm = await opened('stalling', {
      model: 'stall-a',
      timeoutMs: 300,
      streamIdleTimeoutMs: 300,
    });
    const ask = { messages: [{ role: 'user' as const, content: 'Hi' }] };
    closed.length = 0;
    const chat = await testTool.rejectionOf(llm.chat(ask));
    expect(chat).toBeInstanceOf(LlmTimeoutError);
    const stream = await testTool.rejectionOf(
      (async () => {
        for await (const chunk of llm.stream(ask)) {
          expect(chunk).toEqual({ type: 'text', text: 'Hel' });
        }
      })(),
    );
    expect(stream).toBeInstanceOf(LlmTimeoutError);
    await vi.waitFor(() => {
      expect(closed).toEqual(expect.arrayContaining(['converse', 'converse-stream']));
    });
    closed.length = 0;
    const patient = await opened('leaving', { model: 'stall-b' });
    for await (const chunk of patient.stream(ask)) {
      expect(chunk).toEqual({ type: 'text', text: 'Hel' });
      break;
    }
    await vi.waitFor(() => {
      expect(closed).toEqual(['converse-stream']);
    });
  });
});

describe('[3.2] sealed fields', () => {
  it('[3.2.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmBedrockConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    expect(sealed).toEqual([
      'accessKeyId',
      'apiKey',
      'endpoint',
      'region',
      'secretAccessKey',
      'sessionToken',
    ]);
  });
});
