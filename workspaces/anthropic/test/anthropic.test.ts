import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, envSource, type DeveloperError } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmUnavailableError,
  llms,
  type LlmChatResponse,
} from '@leyyo/llm';
import { llmEnvOf, llmSuite } from '@leyyo/llm/testing';
import { LLM_ANTHROPIC_CONFIG, LlmAnthropic, anthropic } from '@leyyo/llm-anthropic';

// Runs against Anthropic when LLM_ANTHROPIC_API_KEY is set; skipped otherwise.
const env = llmEnvOf('LLM_ANTHROPIC');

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
  let server: Server;
  let url = '';

  beforeAll(async () => {
    server = createServer((request, response) => {
      let body = '';
      request.on('data', (chunk: Buffer) => {
        body += chunk.toString();
      });
      request.on('end', () => {
        paths.push(`${request.method ?? ''} ${request.url ?? ''}`);
        const parsed = body === '' ? {} : (JSON.parse(body) as Record<string, unknown>);
        bodies.push(parsed);
        if (status !== 200) {
          response.statusCode = status;
          response.setHeader('content-type', 'application/json');
          response.end(
            JSON.stringify({ type: 'error', error: { type: 'api_error', message: 'x' } }),
          );
          return;
        }
        if (request.url?.startsWith('/v1/models') === true) {
          response.setHeader('content-type', 'application/json');
          response.end(
            JSON.stringify({ data: [], has_more: false, first_id: null, last_id: null }),
          );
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
    expect(of(408)).toBeInstanceOf(LlmUnavailableError);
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
    const error = await llm.embed({ model: 'x', inputs: ['a'] }).then(
      () => undefined,
      (e: unknown) => e,
    );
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
    expect(response.usage).toEqual({ inputTokens: 10, outputTokens: 4 });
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

  it('[3.1.7] maps the stop reasons and a tool input that is not an object', async () => {
    const llm = await connected('finish');
    const finishOf = async (reason: string | null): Promise<LlmChatResponse> => {
      reply = message([{ type: 'tool_use', id: 'toolu_1', name: 'get_time', input: 'x' }], reason);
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
        delta: { type: 'input_json_delta', partial_json: '{broken' },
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
      } else {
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
});
