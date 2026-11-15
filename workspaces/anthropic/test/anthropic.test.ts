import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, type DeveloperError, envSource, registry, Sealed } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmProviderError,
  LlmQuotaError,
  LlmOutputError,
  LlmRequestError,
  LlmTimeoutError,
  LlmUnavailableError,
  llms,
  type LlmChatResponse,
  type LlmChunk,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import {
  anthropic,
  LLM_ANTHROPIC_CONFIG,
  LlmAnthropic,
  LlmAnthropicConfig,
} from '@leyyo/llm-anthropic';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against Anthropic when LLM_ANTHROPIC_API_KEY is set; skipped otherwise.
const env = testTool.envOf('LLM_ANTHROPIC');

describe.skipIf(env['apiKey'] === undefined)('[2] the shared suite on Anthropic', () => {
  llmSuite(2, {
    attach: (name) =>
      LlmAnthropic.create(name)
        .configure({ model: env['model'] ?? 'claude-haiku-5-5', apiKey: env['apiKey'] })
        .attach(),
  });
});

/** A message of the Messages API, as the fake server answers it. */
const message = (
  content: unknown[],
  stopReason: string | null,
  usage: Record<string, unknown> = { input_tokens: 7, output_tokens: 4 },
): Record<string, unknown> => ({
  id: 'msg_1',
  type: 'message',
  role: 'assistant',
  model: 'claude-haiku-5-5',
  content,
  stop_reason: stopReason,
  stop_sequence: null,
  usage,
});

describe('[3.1] Anthropic', () => {
  const bodies: Record<string, unknown>[] = [];
  const paths: string[] = [];
  let reply: Record<string, unknown> = {};
  let events: Record<string, unknown>[] = [];
  let status = 200;
  let server: TestHttpServer;
  let url = '';

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      paths.push(`${request.method} ${request.url}`);
      const parsed = bodyOf(request);
      bodies.push(parsed);
      if (status !== 200) {
        response.statusCode = status;
        response.setHeader('content-type', 'application/json');
        response.end(JSON.stringify({ type: 'error', error: { type: 'api_error', message: 'x' } }));
        return;
      }
      if (request.url.startsWith('/v1/models')) {
        response.setHeader('content-type', 'application/json');
        response.end(JSON.stringify({ data: [], has_more: false, first_id: null, last_id: null }));
        return;
      }
      if (parsed['stream'] === true) {
        response.setHeader('content-type', 'text/event-stream');
        for (const event of events) {
          response.write(`event: ${String(event['type'])}\ndata: ${JSON.stringify(event)}\n\n`);
        }
        response.end();
        return;
      }
      response.setHeader('content-type', 'application/json');
      response.end(JSON.stringify(reply));
    });
    url = server.url;
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
    status = 200;
  });

  /** An attached, connected model on the fake server, or on the given address. */
  const connected = async (name: string, baseUrl = url): Promise<LlmAnthropic> => {
    const llm = LlmAnthropic.create(name)
      .configure({ model: 'claude-haiku-5-5', apiKey: 'none', baseUrl })
      .native({ maxRetries: 0 })
      .attach();
    await llm.connect();
    return llm;
  };

  it('[3.1.1] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = await connected('missing', 'http://127.0.0.1:1');
    expect(llm.isConnected).toBe(true);
    expect(llm.native).toBeInstanceOf(anthropic.Anthropic);
    expect(llm.tech).toBe('anthropic');
    await expect(llm.ping()).rejects.toThrow(LlmUnavailableError);
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hello' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });

  it('[3.1.2] maps the API errors by their status', async () => {
    const llm = await connected('errors');
    const of = (code: number): unknown =>
      llm.mapError(
        anthropic.APIError.generate(code, { error: { message: 'x' } }, 'x', new Headers()),
      );
    expect(of(401)).toBeInstanceOf(LlmAuthenticationError);
    expect(of(403)).toBeInstanceOf(LlmAuthenticationError);
    expect(of(429)).toBeInstanceOf(LlmQuotaError);
    expect(of(400)).toBeInstanceOf(LlmRequestError);
    expect(of(404)).toBeInstanceOf(LlmRequestError);
    expect(of(413)).toBeInstanceOf(LlmRequestError);
    expect(of(422)).toBeInstanceOf(LlmRequestError);
    expect(of(408)).toBeInstanceOf(LlmTimeoutError);
    expect(of(504)).toBeInstanceOf(LlmTimeoutError);
    expect(of(500)).toBeInstanceOf(LlmUnavailableError);
    expect(of(529)).toBeInstanceOf(LlmUnavailableError);
    expect(of(409)).toBeInstanceOf(LlmProviderError);
    expect(llm.mapError(new TypeError('x'))).toBeInstanceOf(LlmProviderError);
    status = 404;
    await expect(
      llm.chat({ model: 'no-such-model', messages: [{ role: 'user', content: 'Hello' }] }),
    ).rejects.toThrow(LlmRequestError);
  });

  it('[3.1.3] ping lists one model; embeddings are refused', async () => {
    const llm = await connected('ping');
    await llm.ping();
    expect(paths.at(-1)).toBe('GET /v1/models?limit=1');
    expect(llm.hasEmbeddings).toBe(false);
    const error = await testTool.rejectionOf(llm.embed({ model: 'x', inputs: ['a'] }));
    expect((error as DeveloperError).code).toBe('leyyo.llm.no-embeddings');
    await llm.close();
  });

  it('[3.1.4] sends the system prompt, the default max_tokens and the options', async () => {
    const llm = await connected('request');
    reply = message([{ type: 'text', text: 'pong', citations: null }], 'end_turn', {
      input_tokens: 7,
      output_tokens: 4,
      cache_creation_input_tokens: 2,
      cache_read_input_tokens: 1,
    });
    const response = await llm.chat({
      system: 'Be short.',
      messages: [{ role: 'user', content: 'ping' }],
      temperature: 0.5,
      topP: 0.9,
      stop: ['END'],
    });
    expect(bodies.at(-1)).toEqual({
      model: 'claude-haiku-5-5',
      max_tokens: 4096,
      system: 'Be short.',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'ping' }] }],
      temperature: 0.5,
      top_p: 0.9,
      stop_sequences: ['END'],
    });
    expect(response.text).toBe('pong');
    expect(response.finish).toBe('stop');
    expect(response.model).toBe('claude-haiku-5-5');
    expect(response.usage).toEqual({
      inputTokens: 10,
      outputTokens: 4,
      cachedInputTokens: 1,
      cacheWriteTokens: 2,
    });
    await llm.chat({ messages: [{ role: 'user', content: 'ping' }], maxTokens: 20 });
    expect(bodies.at(-1)?.['max_tokens']).toBe(20);
    expect(bodies.at(-1)?.['system']).toBeUndefined();
  });

  it('[3.1.5] sends tools, tool choices, tool calls, tool results and images', async () => {
    const llm = await connected('tools');
    reply = message(
      [
        { type: 'text', text: 'Let me check.', citations: null },
        { type: 'tool_use', id: 'toolu_2', name: 'get_weather', input: { city: 'Rome' } },
        { type: 'thinking', thinking: 'x', signature: 'y' },
      ],
      'tool_use',
    );
    const tools = [
      {
        name: 'get_weather',
        description: 'The weather',
        parameters: { type: 'object', properties: { city: { type: 'string' } } },
      },
      { name: 'get_time', description: 'The time' },
    ];
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Weather?' },
            { type: 'image', mediaType: 'image/png', data: 'AAAA' },
          ],
        },
        {
          role: 'assistant',
          content: [
            { type: 'text', text: '' },
            { type: 'tool-call', id: 'toolu_1', name: 'get_weather', input: { city: 'Paris' } },
          ],
        },
        {
          role: 'tool',
          content: [
            { type: 'tool-result', id: 'toolu_1', name: 'get_weather', output: 'Sunny' },
            {
              type: 'tool-result',
              id: 'toolu_0',
              name: 'get_weather',
              output: 'Failed',
              isError: true,
            },
          ],
        },
        { role: 'user', content: 'And Rome?' },
      ],
      tools,
    });
    const body = bodies.at(-1);
    expect(body?.['messages']).toEqual([
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Weather?' },
          { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'AAAA' } },
        ],
      },
      {
        role: 'assistant',
        content: [
          { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: { city: 'Paris' } },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'toolu_1', content: 'Sunny' },
          { type: 'tool_result', tool_use_id: 'toolu_0', content: 'Failed', is_error: true },
          { type: 'text', text: 'And Rome?' },
        ],
      },
    ]);
    expect(body?.['tools']).toEqual([
      {
        name: 'get_weather',
        description: 'The weather',
        input_schema: { type: 'object', properties: { city: { type: 'string' } } },
      },
      {
        name: 'get_time',
        description: 'The time',
        input_schema: { type: 'object', properties: {} },
      },
    ]);
    expect(body?.['tool_choice']).toEqual({ type: 'auto' });
    expect(response.finish).toBe('tool-calls');
    expect(response.text).toBe('Let me check.');
    expect(response.toolCalls).toEqual([
      { id: 'toolu_2', name: 'get_weather', input: { city: 'Rome' } },
    ]);
    const choiceOf = async (
      toolChoice: 'none' | 'required' | { name: string },
    ): Promise<unknown> => {
      await llm.chat({ messages: [{ role: 'user', content: 'x' }], tools, toolChoice });
      return bodies.at(-1)?.['tool_choice'];
    };
    expect(await choiceOf('none')).toEqual({ type: 'none' });
    expect(await choiceOf('required')).toEqual({ type: 'any' });
    expect(await choiceOf({ name: 'get_time' })).toEqual({ type: 'tool', name: 'get_time' });
  });

  it('[3.1.6] asks for structured output with output_config and parses the JSON', async () => {
    const llm = await connected('output');
    reply = message([{ type: 'text', text: '{"city":"Paris"}', citations: null }], 'end_turn');
    const schema = { type: 'object', properties: { city: { type: 'string' } } };
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'Paris' }],
      output: { name: 'place', schema },
    });
    expect(bodies.at(-1)?.['output_config']).toEqual({
      format: { type: 'json_schema', schema },
    });
    expect(response.output).toEqual({ city: 'Paris' });
  });

  it('[3.1.7] maps the stop reasons and a tool call without input', async () => {
    const llm = await connected('finish');
    const finishOf = async (reason: string | null): Promise<LlmChatResponse> => {
      reply = message([{ type: 'tool_use', id: 'toolu_1', name: 'get_time', input: {} }], reason);
      return llm.chat({ messages: [{ role: 'user', content: 'x' }] });
    };
    expect((await finishOf('max_tokens')).finish).toBe('length');
    expect((await finishOf('stop_sequence')).finish).toBe('stop');
    expect((await finishOf('refusal')).finish).toBe('content-filter');
    expect((await finishOf('pause_turn')).finish).toBe('other');
    const response = await finishOf(null);
    expect(response.finish).toBe('stop');
    expect(response.toolCalls[0]?.input).toEqual({});
  });

  it('[3.1.8] a stream gives the text deltas, then the whole answer with its tool calls', async () => {
    const llm = await connected('stream');
    events = [
      {
        type: 'message_start',
        message: message([], null, { input_tokens: 9, output_tokens: 1 }),
      },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: 'He' } },
      { type: 'ping' },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'llo' } },
      { type: 'content_block_stop', index: 0 },
      {
        type: 'content_block_start',
        index: 1,
        content_block: { type: 'tool_use', id: 'toolu_1', name: 'get_weather', input: {} },
      },
      {
        type: 'content_block_delta',
        index: 1,
        delta: { type: 'input_json_delta', partial_json: '{"city":' },
      },
      {
        type: 'content_block_delta',
        index: 1,
        delta: { type: 'input_json_delta', partial_json: '"Paris"}' },
      },
      { type: 'content_block_stop', index: 1 },
      {
        type: 'content_block_start',
        index: 2,
        content_block: { type: 'tool_use', id: 'toolu_2', name: 'get_time', input: {} },
      },
      {
        type: 'content_block_delta',
        index: 2,
        delta: { type: 'input_json_delta', partial_json: '{}' },
      },
      { type: 'content_block_delta', index: 5, delta: { type: 'text_delta', text: 'lost' } },
      {
        type: 'message_delta',
        delta: { stop_reason: 'tool_use', stop_sequence: null },
        usage: { output_tokens: 12, input_tokens: null },
      },
      { type: 'message_stop' },
    ];
    const texts: string[] = [];
    let done: LlmChatResponse | undefined;
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Hi' }],
      tools: [{ name: 'get_weather', description: 'The weather' }],
    })) {
      if (chunk.type === 'text') {
        texts.push(chunk.text);
      } else if (chunk.type === 'done') {
        done = chunk.response;
      }
    }
    expect(bodies.at(-1)?.['stream']).toBe(true);
    expect(texts).toEqual(['He', 'llo']);
    expect(done?.text).toBe('Hello');
    expect(done?.finish).toBe('tool-calls');
    expect(done?.usage).toEqual({ inputTokens: 9, outputTokens: 12 });
    expect(done?.toolCalls).toEqual([
      { id: 'toolu_1', name: 'get_weather', input: { city: 'Paris' } },
      { id: 'toolu_2', name: 'get_time', input: {} },
    ]);
    events = [
      { type: 'message_start', message: message([], null) },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Done' } },
      {
        type: 'message_delta',
        delta: { stop_reason: 'end_turn', stop_sequence: null },
        usage: { output_tokens: 2, input_tokens: 8 },
      },
    ];
    const chunks = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    const last = chunks.at(-1);
    expect(last?.type === 'done' ? last.response.usage : undefined).toEqual({
      inputTokens: 8,
      outputTokens: 2,
    });
    expect(last?.type === 'done' ? last.response.finish : undefined).toBe('stop');
  });

  it('[3.1.9] reads LLM_ANTHROPIC_*; the client reads no variable of its own', async () => {
    vi.stubEnv('LLM_ANTHROPIC_API_KEY', 'sk-ant');
    vi.stubEnv('LLM_ANTHROPIC_MODEL', 'claude-opus');
    vi.stubEnv('ANTHROPIC_BASE_URL', 'http://anthropic.local');
    vi.stubEnv('ANTHROPIC_AUTH_TOKEN', 'token-env');
    const llm = LlmAnthropic.create().configure(LLM_ANTHROPIC_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(llm.$leyyo.options()).toMatchObject({
      apiKey: 'sk-ant',
      model: 'claude-opus',
      baseUrl: 'http://anthropic.local',
    });
    await llm.connect();
    expect(llm.native.apiKey).toBe('sk-ant');
    expect(llm.native.authToken).toBeNull();
    expect(llm.native.baseURL).toBe('http://anthropic.local');
    const plain = LlmAnthropic.create('plain')
      .configure({ model: 'claude-haiku-5-5' })
      .native({ authToken: 'token-own' })
      .attach();
    vi.stubEnv('ANTHROPIC_API_KEY', 'sk-env');
    vi.stubEnv('ANTHROPIC_BASE_URL', undefined);
    await plain.connect();
    expect(plain.native.apiKey).toBeNull();
    expect(plain.native.authToken).toBe('token-own');
    expect(plain.native.baseURL).toBe('https://api.anthropic.com');
  });

  it('[3.1.10] sends images by URL and documents; caches the prefix on request', async () => {
    const llm = await connected('documents');
    reply = message([{ type: 'text', text: 'Read', citations: null }], 'end_turn');
    await llm.chat({
      system: 'Be short.',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'image', url: 'https://example.com/a.png' },
            { type: 'file', mediaType: 'application/pdf', data: 'JVBE', name: 'a.pdf' },
            { type: 'file', mediaType: 'application/pdf', url: 'https://example.com/a.pdf' },
            {
              type: 'file',
              mediaType: 'text/plain',
              data: Buffer.from('plain').toString('base64'),
            },
          ],
        },
        { role: 'assistant', content: 'Seen' },
        { role: 'user', content: 'Summary?' },
      ],
      tools: [
        { name: 'a', description: 'A' },
        { name: 'b', description: 'B' },
      ],
      promptCache: true,
    });
    const body = bodies.at(-1) ?? {};
    expect(body['system']).toEqual([
      { type: 'text', text: 'Be short.', cache_control: { type: 'ephemeral' } },
    ]);
    const tools = body['tools'] as Record<string, unknown>[];
    expect(tools[0]?.['cache_control']).toBeUndefined();
    expect(tools[1]?.['cache_control']).toEqual({ type: 'ephemeral' });
    expect(body['messages']).toEqual([
      {
        role: 'user',
        content: [
          { type: 'image', source: { type: 'url', url: 'https://example.com/a.png' } },
          {
            type: 'document',
            source: { type: 'base64', media_type: 'application/pdf', data: 'JVBE' },
            title: 'a.pdf',
          },
          { type: 'document', source: { type: 'url', url: 'https://example.com/a.pdf' } },
          { type: 'document', source: { type: 'text', media_type: 'text/plain', data: 'plain' } },
        ],
      },
      {
        role: 'assistant',
        content: [{ type: 'text', text: 'Seen', cache_control: { type: 'ephemeral' } }],
      },
      { role: 'user', content: [{ type: 'text', text: 'Summary?' }] },
    ]);
  });

  it('[3.1.11] thinking: a budget or an effort, signed reasoning back and forth', async () => {
    const llm = await connected('thinking');
    reply = message(
      [
        { type: 'thinking', thinking: 'Hmm', signature: 'sig-1' },
        { type: 'redacted_thinking', data: 'enc' },
        { type: 'text', text: 'Yes', citations: null },
      ],
      'end_turn',
      { input_tokens: 7, output_tokens: 9, output_tokens_details: { thinking_tokens: 5 } },
    );
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'Sure?' }],
      reasoning: { budgetTokens: 2048 },
    });
    expect(bodies.at(-1)).toMatchObject({
      max_tokens: 4096 + 2048,
      thinking: { type: 'enabled', budget_tokens: 2048, display: 'summarized' },
    });
    expect(response.reasoning).toBe('Hmm');
    expect(response.usage).toEqual({ inputTokens: 7, outputTokens: 9, reasoningTokens: 5 });
    expect(response.message.content).toEqual([
      { type: 'reasoning', text: 'Hmm', signature: 'sig-1' },
      { type: 'reasoning', text: '', data: 'enc' },
      { type: 'text', text: 'Yes' },
    ]);
    await llm.chat({
      messages: [
        { role: 'user', content: 'Sure?' },
        response.message,
        { role: 'assistant', content: [{ type: 'reasoning', text: 'unsigned' }] },
        { role: 'user', content: 'Why?' },
      ],
      reasoning: { effort: 'low' },
      maxTokens: 100,
    });
    const body = bodies.at(-1) ?? {};
    expect(body).toMatchObject({
      max_tokens: 100,
      thinking: { type: 'adaptive', display: 'summarized' },
      output_config: { effort: 'low' },
    });
    expect((body['messages'] as unknown[])[1]).toEqual({
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'Hmm', signature: 'sig-1' },
        { type: 'redacted_thinking', data: 'enc' },
        { type: 'text', text: 'Yes' },
      ],
    });
  });

  it('[3.1.12] a stream gives the thinking as reasoning chunks, signed', async () => {
    const llm = await connected('thinking-stream');
    events = [
      { type: 'message_start', message: message([], null, { input_tokens: 3, output_tokens: 1 }) },
      {
        type: 'content_block_start',
        index: 0,
        content_block: { type: 'thinking', thinking: '', signature: '' },
      },
      { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'Hm' } },
      {
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'signature_delta', signature: 's1' },
      },
      { type: 'content_block_stop', index: 0 },
      { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'Ok' } },
      {
        type: 'message_delta',
        delta: { stop_reason: 'end_turn', stop_sequence: null },
        usage: { output_tokens: 6, cache_read_input_tokens: 2 },
      },
      { type: 'message_stop' },
    ];
    const chunks: LlmChunk[] = [];
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Hi' }],
      reasoning: {},
    })) {
      chunks.push(chunk);
    }
    expect(chunks.slice(0, 2)).toEqual([
      { type: 'reasoning', text: 'Hm' },
      { type: 'text', text: 'Ok' },
    ]);
    expect(chunks.at(-1)).toMatchObject({
      type: 'done',
      response: {
        reasoning: 'Hm',
        message: {
          content: [
            { type: 'reasoning', text: 'Hm', signature: 's1' },
            { type: 'text', text: 'Ok' },
          ],
        },
        usage: { inputTokens: 5, outputTokens: 6, cachedInputTokens: 2 },
      },
    });
  });

  it('[3.1.13] maxRetries reaches the client', async () => {
    const llm = LlmAnthropic.create('retries')
      .configure({ model: 'claude-haiku-5-5', apiKey: 'none', baseUrl: url, maxRetries: 1 })
      .attach();
    await llm.connect();
    expect(llm.native.maxRetries).toBe(1);
  });

  it('[3.1.14] audio is refused before a call', async () => {
    const llm = await connected('audio');
    expect(llm.audioTypes).toEqual([]);
    const count = paths.length;
    const error = await testTool.rejectionOf(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' }] },
        ],
      }),
    );
    expect((error as DeveloperError).code).toBe('leyyo.llm.not-supported');
    expect(paths.length).toBe(count);
  });

  it('[3.1.15] errors of a stream by their type; bad tool input fails; Retry-After', async () => {
    const llm = await connected('types');
    const seen: unknown[] = [];
    const streamed = async (): Promise<unknown> => {
      try {
        for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
          seen.push(chunk);
        }
      } catch (e) {
        return e;
      }
      return undefined;
    };
    const start = { type: 'message_start', message: message([], null) };
    const failing = (type: string): Record<string, unknown>[] => [
      start,
      { type: 'error', error: { type, message: 'x' } },
    ];
    events = failing('overloaded_error');
    expect(await streamed()).toBeInstanceOf(LlmUnavailableError);
    events = failing('rate_limit_error');
    expect(await streamed()).toBeInstanceOf(LlmQuotaError);
    events = failing('invalid_request_error');
    expect(await streamed()).toBeInstanceOf(LlmRequestError);
    events = [
      start,
      {
        type: 'content_block_start',
        index: 0,
        content_block: { type: 'tool_use', id: 'toolu_1', name: 'get_time', input: {} },
      },
      {
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'input_json_delta', partial_json: '{"zone":"Europe/Is' },
      },
      {
        type: 'message_delta',
        delta: { stop_reason: 'max_tokens', stop_sequence: null },
        usage: { output_tokens: 1, input_tokens: null },
      },
      { type: 'message_stop' },
    ];
    const truncated = await streamed();
    expect(truncated).toBeInstanceOf(LlmOutputError);
    expect((truncated as LlmOutputError).params).toMatchObject({ reason: 'tool-arguments' });
    reply = message([{ type: 'tool_use', id: 'toolu_1', name: 'get_time', input: 'x' }], null);
    await expect(llm.chat({ messages: [{ role: 'user', content: 'x' }] })).rejects.toThrow(
      LlmOutputError,
    );
    const quota = llm.mapError(
      anthropic.APIError.generate(
        429,
        { error: { message: 'x' } },
        'x',
        new Headers({ 'retry-after': '7' }),
      ),
    );
    expect(quota).toBeInstanceOf(LlmQuotaError);
    expect(quota.params).toMatchObject({ retryAfterMs: 7000 });
    expect(llm.mapError(new anthropic.APIConnectionTimeoutError())).toBeInstanceOf(LlmTimeoutError);
  });

  it('[3.1.16] a stream that ends without its stop reason is cut, never a finished answer', async () => {
    const llm = await connected('cut');
    events = [
      { type: 'message_start', message: message([], null) },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Hel' } },
    ];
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

  it('[3.1.17] a server that stalls after its headers times out; a stream the caller leaves ends its request', async () => {
    const closed: string[] = [];
    const stalling = await testKit.httpServer((request, response) => {
      const isStream = bodyOf(request)['stream'] === true;
      response.on('close', () => {
        closed.push(isStream ? 'stream' : request.path);
      });
      response.writeHead(200, {
        'content-type': isStream ? 'text/event-stream' : 'application/json',
      });
      if (isStream) {
        for (const event of [
          { type: 'message_start', message: message([], null) },
          { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Hel' } },
        ]) {
          response.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
        }
      } else {
        response.flushHeaders();
      }
      return undefined;
    });
    try {
      const llm = LlmAnthropic.create('stalling')
        .configure({
          model: 'claude-haiku-5-5',
          apiKey: 'none',
          baseUrl: stalling.url,
          timeoutMs: 300,
          streamIdleTimeoutMs: 300,
          pingTimeoutMs: 300,
        })
        .native({ maxRetries: 0 })
        .attach();
      await llm.connect();
      const ask = { messages: [{ role: 'user' as const, content: 'Hi' }] };
      const chat = await testTool.rejectionOf(llm.chat(ask));
      expect((chat as LlmTimeoutError).params).toMatchObject({ op: 'chat', timeoutMs: 300 });
      expect(await testTool.rejectionOf(llm.ping())).toBeInstanceOf(LlmTimeoutError);
      await vi.waitFor(() => {
        expect(closed).toEqual(expect.arrayContaining(['/v1/messages', '/v1/models']));
      });
      closed.length = 0;
      for await (const chunk of llm.stream(ask)) {
        expect(chunk).toEqual({ type: 'text', text: 'Hel' });
        break;
      }
      await vi.waitFor(() => {
        expect(closed).toEqual(['stream']);
      });
    } finally {
      await stalling.close();
    }
  });
});

describe('[3.2] sealed fields', () => {
  it('[3.2.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmAnthropicConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    expect(sealed).toEqual(['apiKey', 'baseUrl']);
  });
});
