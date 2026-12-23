import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, type DeveloperError, registry, Sealed } from '@leyyo/core';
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
import { llmSuite } from '@leyyo/llm-testing';
import { testMatch, testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import { LLM_ANTHROPIC_CONFIG, LlmAnthropic, LlmAnthropicConfig } from '@leyyo/llm-anthropic';
import { anthropic } from '@leyyo/llm-anthropic/sdk';
import { vitestKit } from '@leyyo/test/vitest';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against Anthropic when LLM_ANTHROPIC_API_KEY is set; skipped otherwise.
const env = testTool.envOf('LLM_ANTHROPIC');

describe.skipIf(env['apiKey'] === undefined)('the shared suite on Anthropic', () => {
  vitestKit.useRealRun({
    package: '@leyyo/llm-anthropic',
    target: 'Anthropic API',
    kind: 'account',
  });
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

describe('Anthropic', () => {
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

  test('[llm-t51] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = await connected('missing', 'http://127.0.0.1:1');
    assert.equal(llm.isConnected, true);
    assert.ok(llm.native instanceof anthropic.Anthropic);
    assert.equal(llm.tech, 'anthropic');
    await assert.rejects(llm.ping(), LlmUnavailableError);
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hello' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t52] maps the API errors by their status', async () => {
    const llm = await connected('errors');
    const of = (code: number): unknown =>
      llm.mapError(
        anthropic.APIError.generate(code, { error: { message: 'x' } }, 'x', new Headers()),
      );
    assert.ok(of(401) instanceof LlmAuthenticationError);
    assert.ok(of(403) instanceof LlmAuthenticationError);
    assert.ok(of(429) instanceof LlmQuotaError);
    assert.ok(of(400) instanceof LlmRequestError);
    assert.ok(of(404) instanceof LlmRequestError);
    assert.ok(of(413) instanceof LlmRequestError);
    assert.ok(of(422) instanceof LlmRequestError);
    assert.ok(of(408) instanceof LlmTimeoutError);
    assert.ok(of(504) instanceof LlmTimeoutError);
    assert.ok(of(500) instanceof LlmUnavailableError);
    assert.ok(of(529) instanceof LlmUnavailableError);
    assert.ok(of(409) instanceof LlmProviderError);
    assert.ok(llm.mapError(new TypeError('x')) instanceof LlmProviderError);
    status = 404;
    await assert.rejects(
      llm.chat({ model: 'no-such-model', messages: [{ role: 'user', content: 'Hello' }] }),
      LlmRequestError,
    );
  });

  test('[llm-t53] ping lists one model; embeddings are refused', async () => {
    const llm = await connected('ping');
    await llm.ping();
    assert.equal(paths.at(-1), 'GET /v1/models?limit=1');
    assert.equal(llm.hasEmbeddings, false);
    const error = await testTool.rejectionOf(llm.embed({ model: 'x', inputs: ['a'] }));
    assert.equal((error as DeveloperError).code, 'leyyo.llm.no-embeddings');
    await llm.close();
  });

  test('[llm-t54] sends the system prompt, the default max_tokens and the options', async () => {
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
    testMatch.same(bodies.at(-1), {
      model: 'claude-haiku-5-5',
      max_tokens: 4096,
      system: 'Be short.',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'ping' }] }],
      temperature: 0.5,
      top_p: 0.9,
      stop_sequences: ['END'],
    });
    assert.equal(response.text, 'pong');
    assert.equal(response.finish, 'stop');
    assert.equal(response.model, 'claude-haiku-5-5');
    testMatch.same(response.usage, {
      inputTokens: 10,
      outputTokens: 4,
      cachedInputTokens: 1,
      cacheWriteTokens: 2,
    });
    await llm.chat({ messages: [{ role: 'user', content: 'ping' }], maxTokens: 20 });
    assert.equal(bodies.at(-1)?.['max_tokens'], 20);
    assert.equal(bodies.at(-1)?.['system'], undefined);
  });

  test('[llm-t55] sends tools, tool choices, tool calls, tool results and images', async () => {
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
    testMatch.same(body?.['messages'], [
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
    testMatch.same(body?.['tools'], [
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
    testMatch.same(body?.['tool_choice'], { type: 'auto' });
    assert.equal(response.finish, 'tool-calls');
    assert.equal(response.text, 'Let me check.');
    testMatch.same(response.toolCalls, [
      { id: 'toolu_2', name: 'get_weather', input: { city: 'Rome' } },
    ]);
    const choiceOf = async (
      toolChoice: 'none' | 'required' | { name: string },
    ): Promise<unknown> => {
      await llm.chat({ messages: [{ role: 'user', content: 'x' }], tools, toolChoice });
      return bodies.at(-1)?.['tool_choice'];
    };
    testMatch.same(await choiceOf('none'), { type: 'none' });
    testMatch.same(await choiceOf('required'), { type: 'any' });
    testMatch.same(await choiceOf({ name: 'get_time' }), { type: 'tool', name: 'get_time' });
  });

  test('[llm-t56] asks for structured output with output_config and parses the JSON', async () => {
    const llm = await connected('output');
    reply = message([{ type: 'text', text: '{"city":"Paris"}', citations: null }], 'end_turn');
    const schema = { type: 'object', properties: { city: { type: 'string' } } };
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'Paris' }],
      output: { name: 'place', schema },
    });
    testMatch.same(bodies.at(-1)?.['output_config'], {
      format: { type: 'json_schema', schema },
    });
    testMatch.same(response.output, { city: 'Paris' });
  });

  test('[llm-t57] maps the stop reasons and a tool call without input', async () => {
    const llm = await connected('finish');
    const finishOf = async (reason: string | null): Promise<LlmChatResponse> => {
      reply = message([{ type: 'tool_use', id: 'toolu_1', name: 'get_time', input: {} }], reason);
      return llm.chat({ messages: [{ role: 'user', content: 'x' }] });
    };
    assert.equal((await finishOf('max_tokens')).finish, 'length');
    assert.equal((await finishOf('stop_sequence')).finish, 'stop');
    assert.equal((await finishOf('refusal')).finish, 'content-filter');
    assert.equal((await finishOf('pause_turn')).finish, 'other');
    const response = await finishOf(null);
    assert.equal(response.finish, 'stop');
    testMatch.same(response.toolCalls[0]?.input, {});
  });

  test('[llm-t58] a stream gives the text deltas, then the whole answer with its tool calls', async () => {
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
    assert.equal(bodies.at(-1)?.['stream'], true);
    testMatch.same(texts, ['He', 'llo']);
    assert.equal(done?.text, 'Hello');
    assert.equal(done.finish, 'tool-calls');
    testMatch.same(done.usage, { inputTokens: 9, outputTokens: 12 });
    testMatch.same(done.toolCalls, [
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
    testMatch.same(last?.type === 'done' ? last.response.usage : undefined, {
      inputTokens: 8,
      outputTokens: 2,
    });
    assert.equal(last?.type === 'done' ? last.response.finish : undefined, 'stop');
  });

  test('[llm-t59] reads LLM_ANTHROPIC_*; the client reads no variable of its own', async () => {
    vi.stubEnv('ANTHROPIC_BASE_URL', 'https://anthropic.local');
    vi.stubEnv('ANTHROPIC_AUTH_TOKEN', 'token-env');
    const llm = LlmAnthropic.create().configure(LLM_ANTHROPIC_CONFIG).attach();
    config.load({
      sources: [
        testTool.source({
          LLM_ANTHROPIC_API_KEY: 'sk-ant',
          LLM_ANTHROPIC_MODEL: 'claude-opus',
          ANTHROPIC_BASE_URL: 'https://anthropic.local',
          ANTHROPIC_AUTH_TOKEN: 'token-env',
        }),
      ],
    });
    testMatch.like(llm.$leyyo.options(), {
      apiKey: 'sk-ant',
      model: 'claude-opus',
      baseUrl: 'https://anthropic.local',
    });
    await llm.connect();
    assert.equal(llm.native.apiKey, 'sk-ant');
    assert.equal(llm.native.authToken, null);
    assert.equal(llm.native.baseURL, 'https://anthropic.local');
    const plain = LlmAnthropic.create('plain')
      .configure({ model: 'claude-haiku-5-5' })
      .native({ authToken: 'token-own' })
      .attach();
    vi.stubEnv('ANTHROPIC_API_KEY', 'sk-env');
    vi.stubEnv('ANTHROPIC_BASE_URL', undefined);
    await plain.connect();
    assert.equal(plain.native.apiKey, null);
    assert.equal(plain.native.authToken, 'token-own');
    assert.equal(plain.native.baseURL, 'https://api.anthropic.com');
  });

  test('[llm-t60] sends images by URL and documents; caches the prefix on request', async () => {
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
    testMatch.same(body['system'], [
      { type: 'text', text: 'Be short.', cache_control: { type: 'ephemeral' } },
    ]);
    const tools = body['tools'] as Record<string, unknown>[];
    assert.equal(tools[0]?.['cache_control'], undefined);
    testMatch.same(tools[1]?.['cache_control'], { type: 'ephemeral' });
    testMatch.same(body['messages'], [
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

  test('[llm-t61] thinking: a budget or an effort, signed reasoning back and forth', async () => {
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
    testMatch.like(bodies.at(-1), {
      max_tokens: 4096 + 2048,
      thinking: { type: 'enabled', budget_tokens: 2048, display: 'summarized' },
    });
    assert.equal(response.reasoning, 'Hmm');
    testMatch.same(response.usage, { inputTokens: 7, outputTokens: 9, reasoningTokens: 5 });
    testMatch.same(response.message.content, [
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
    testMatch.like(body, {
      max_tokens: 100,
      thinking: { type: 'adaptive', display: 'summarized' },
      output_config: { effort: 'low' },
    });
    testMatch.same((body['messages'] as unknown[])[1], {
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'Hmm', signature: 'sig-1' },
        { type: 'redacted_thinking', data: 'enc' },
        { type: 'text', text: 'Yes' },
      ],
    });
  });

  test('[llm-t62] a stream gives the thinking as reasoning chunks, signed', async () => {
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
    testMatch.same(chunks.slice(0, 2), [
      { type: 'reasoning', text: 'Hm' },
      { type: 'text', text: 'Ok' },
    ]);
    testMatch.like(chunks.at(-1), {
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

  test('[llm-t63] maxRetries reaches the client', async () => {
    const llm = LlmAnthropic.create('retries')
      .configure({ model: 'claude-haiku-5-5', apiKey: 'none', baseUrl: url, maxRetries: 1 })
      .attach();
    await llm.connect();
    assert.equal(llm.native.maxRetries, 1);
  });

  test('[llm-t64] audio is refused before a call', async () => {
    const llm = await connected('audio');
    testMatch.same(llm.audioTypes, []);
    const count = paths.length;
    const error = await testTool.rejectionOf(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' }] },
        ],
      }),
    );
    assert.equal((error as DeveloperError).code, 'leyyo.llm.not-supported');
    assert.equal(paths.length, count);
  });

  test('[llm-t65] errors of a stream by their type; bad tool input fails; Retry-After', async () => {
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
    assert.ok((await streamed()) instanceof LlmUnavailableError);
    events = failing('rate_limit_error');
    assert.ok((await streamed()) instanceof LlmQuotaError);
    events = failing('invalid_request_error');
    assert.ok((await streamed()) instanceof LlmRequestError);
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
    assert.ok(truncated instanceof LlmOutputError);
    testMatch.like(truncated.params, { reason: 'tool-arguments' });
    reply = message([{ type: 'tool_use', id: 'toolu_1', name: 'get_time', input: 'x' }], null);
    await assert.rejects(llm.chat({ messages: [{ role: 'user', content: 'x' }] }), LlmOutputError);
    const quota = llm.mapError(
      anthropic.APIError.generate(
        429,
        { error: { message: 'x' } },
        'x',
        new Headers({ 'retry-after': '7' }),
      ),
    );
    assert.ok(quota instanceof LlmQuotaError);
    testMatch.like(quota.params, { retryAfterMs: 7000 });
    assert.ok(llm.mapError(new anthropic.APIConnectionTimeoutError()) instanceof LlmTimeoutError);
  });

  test('[llm-t66] a stream that ends without its stop reason is cut, never a finished answer', async () => {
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
    testMatch.same(chunks, [{ type: 'text', text: 'Hel' }]);
    assert.ok(cut instanceof LlmProviderError);
    testMatch.like(cut.params, { op: 'stream', reason: 'truncated' });
  });

  test('[llm-t67] a server that stalls after its headers times out; a stream the caller leaves ends its request', async () => {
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
      testMatch.like((chat as LlmTimeoutError).params, { op: 'chat', timeoutMs: 300 });
      assert.ok((await testTool.rejectionOf(llm.ping())) instanceof LlmTimeoutError);
      await vi.waitFor(() => {
        testMatch.same(closed, testMatch.someOf(['/v1/messages', '/v1/models']));
      });
      closed.length = 0;
      for await (const chunk of llm.stream(ask)) {
        testMatch.same(chunk, { type: 'text', text: 'Hel' });
        break;
      }
      await vi.waitFor(() => {
        testMatch.same(closed, ['stream']);
      });
    } finally {
      await stalling.close();
    }
  });
});

describe('sealed fields', () => {
  test('[llm-t68] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmAnthropicConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl']);
  });
});
