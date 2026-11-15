import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import {
  config,
  DeveloperError,
  envSource,
  logger,
  registry,
  Sealed,
  type SourceOpened,
} from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmOutputError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmTimeoutError,
  LlmUnavailableError,
  llms,
  type LlmChunk,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import {
  LLM_OPENAI_CONFIG,
  LlmOpenai,
  LlmOpenaiConfig,
  openai,
  OpenaiApiItems,
  openaiComputer,
  OpenaiComputerEnvironmentItems,
} from '@leyyo/llm-openai';
import en from '../src/assets/i18n/en.json' with { type: 'json' };

/** Every chunk of a stream. */
async function chunksOf(stream: AsyncIterable<LlmChunk>): Promise<LlmChunk[]> {
  const chunks: LlmChunk[] = [];
  for await (const chunk of stream) {
    chunks.push(chunk);
  }
  return chunks;
}

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against OpenAI when LLM_OPENAI_API_KEY is set, or against a compatible server when
// LLM_OPENAI_BASE_URL is (`http://localhost:11434/v1` of my-ollama); skipped otherwise.
const env = testTool.envOf('LLM_OPENAI');

describe.skipIf(env['apiKey'] === undefined && env['baseUrl'] === undefined)(
  '[2] the shared suite on OpenAI',
  () => {
    llmSuite(2, {
      attach: (name) =>
        LlmOpenai.create(name)
          .configure({
            model: env['model'] ?? 'gpt-5-mini',
            embeddingModel: env['embeddingModel'] ?? 'text-embedding-3-small',
            apiKey: env['apiKey'],
            baseUrl: env['baseUrl'],
          })
          .attach(),
    });
  },
);

describe('[3.1] OpenAI', () => {
  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  /** An attached model on a client of its own. */
  const attached = (name: string, baseUrl = 'http://127.0.0.1:1'): LlmOpenai =>
    LlmOpenai.create(name)
      .configure({ model: 'gpt-5-mini', apiKey: 'none', baseUrl })
      .native({ maxRetries: 0 })
      .attach();

  it('[3.1.1] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = attached('missing');
    await llm.connect();
    expect(llm.isConnected).toBe(true);
    await expect(llm.ping()).rejects.toThrow(LlmUnavailableError);
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hello' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });

  it('[3.1.2] maps the API errors by their status', () => {
    const llm = attached('errors');
    const of = (status: number): unknown =>
      llm.mapError(
        openai.APIError.generate(status, { error: { message: 'x' } }, 'x', new Headers()),
      );
    expect(of(401)).toBeInstanceOf(LlmAuthenticationError);
    expect(of(403)).toBeInstanceOf(LlmAuthenticationError);
    expect(of(429)).toBeInstanceOf(LlmQuotaError);
    expect(of(400)).toBeInstanceOf(LlmRequestError);
    expect(of(404)).toBeInstanceOf(LlmRequestError);
    expect(of(500)).toBeInstanceOf(LlmUnavailableError);
    expect(of(503)).toBeInstanceOf(LlmUnavailableError);
  });

  it('[3.1.4] the main connection reads LLM_OPENAI_*, another name its own keys', async () => {
    vi.stubEnv('LLM_OPENAI_API_KEY', 'sk-main');
    vi.stubEnv('LLM_OPENAI_MODEL', 'gpt-main');
    vi.stubEnv('LLM_OPENAI_MAX_TOKENS', '300');
    vi.stubEnv('OPENAI_BASE_URL', 'http://main.local/v1');
    vi.stubEnv('LLM_OPENAI_SUMMARY_API_KEY', 'sk-summary');
    vi.stubEnv('LLM_OPENAI_SUMMARY_BASE_URL', 'http://summary.local/v1');
    const main = LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach();
    const summary = LlmOpenai.create('summary').configure(LLM_OPENAI_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(main.$leyyo.options()).toMatchObject({
      apiKey: 'sk-main',
      model: 'gpt-main',
      maxTokens: 300,
      baseUrl: 'http://main.local/v1',
    });
    expect(main.model).toBe('gpt-main');
    expect(summary.$leyyo.options()).toMatchObject({
      apiKey: 'sk-summary',
      baseUrl: 'http://summary.local/v1',
    });
    await main.connect();
    expect(main.native.apiKey).toBe('sk-main');
    expect(main.native.baseURL).toBe('http://main.local/v1');
  });

  it('[3.1.5] the client reads no environment variable; the options win over .native()', async () => {
    vi.stubEnv('OPENAI_API_KEY', 'sk-env');
    vi.stubEnv('OPENAI_BASE_URL', 'http://env.local/v1');
    vi.stubEnv('OPENAI_ORG_ID', 'org-env');
    const warn = vi.fn();
    vi.spyOn(logger, 'named').mockReturnValue({ warn } as unknown as ReturnType<
      typeof logger.named
    >);
    const keyless = LlmOpenai.create('keyless').configure({ model: 'm' }).attach();
    await expect(keyless.connect()).rejects.toThrow(LlmProviderError);
    const plain = LlmOpenai.create('plain').configure({ model: 'm', apiKey: 'sk-own' }).attach();
    await plain.connect();
    expect(plain.native.apiKey).toBe('sk-own');
    expect(plain.native.baseURL).toBe('https://api.openai.com/v1');
    expect(plain.native.organization).toBeNull();
    expect(warn).not.toHaveBeenCalled();
    const both = LlmOpenai.create('both')
      .configure({ model: 'm', apiKey: 'sk-own' })
      .native({ apiKey: 'sk-native', organization: 'org-native', maxRetries: 0 })
      .attach();
    await both.connect();
    expect(both.native.apiKey).toBe('sk-own');
    expect(both.native.organization).toBe('org-native');
    expect(both.native.maxRetries).toBe(0);
    expect(warn).toHaveBeenCalledWith('Options of .native(...) are overridden by the options', {
      llm: 'both',
      options: ['apiKey'],
    });
  });

  it('[3.1.6] a hook gets the API key as a digest, never the key', async () => {
    const opened: SourceOpened[] = [];
    llms.hook({ opened: (e) => void opened.push(e) });
    const llm = LlmOpenai.create('hooked').configure({ model: 'm', apiKey: 'sk-secret' }).attach();
    await llm.connect();
    await testTool.flush();
    expect(opened[0]).toMatchObject({ area: 'llm', tech: 'openai', given: 'options' });
    expect(opened[0]?.fields['model']).toBe('m');
    expect(JSON.stringify(opened[0])).not.toContain('sk-secret');
    expect(opened[0]?.omitted).toContain('apiKey');
  });
});

describe('[3.2] the Chat Completions API', () => {
  /** What the fake server answers next, by path; a function gets the request body. */
  const answers = new Map<string, (body: Record<string, unknown>) => string>();
  const bodies: Record<string, unknown>[] = [];
  let server: TestHttpServer;
  let url = '';

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      const parsed = bodyOf(request);
      bodies.push(parsed);
      const answer = answers.get(request.url);
      const isStream = parsed['stream'] === true;
      response.setHeader('content-type', isStream ? 'text/event-stream' : 'application/json');
      response.end(answer?.(parsed) ?? '{}');
    });
    url = server.url;
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    llms.$testReset();
    answers.clear();
  });

  /** An open model on the fake server. */
  const opened = async (): Promise<LlmOpenai> => {
    const llm = LlmOpenai.create('fake')
      .configure({ model: 'gpt-x', embeddingModel: 'emb-x', apiKey: 'none', baseUrl: url })
      .native({ maxRetries: 0 })
      .attach();
    await llm.connect();
    return llm;
  };

  /** A completion of the API. */
  const completion = (message: Record<string, unknown>, finish: string): string =>
    JSON.stringify({
      id: 'x',
      object: 'chat.completion',
      created: 0,
      model: 'gpt-x-2026',
      choices: [{ index: 0, message: { role: 'assistant', ...message }, finish_reason: finish }],
      usage: { prompt_tokens: 7, completion_tokens: 2, total_tokens: 9 },
    });

  it('[3.2.1] sends the system prompt, the messages, the tools and the options', async () => {
    const llm = await opened();
    answers.set('/chat/completions', () =>
      completion(
        {
          content: null,
          tool_calls: [
            { id: 'c1', type: 'function', function: { name: 'find', arguments: '{"q":"x"}' } },
            { id: 'c2', type: 'function', function: { name: 'list', arguments: '' } },
          ],
        },
        'tool_calls',
      ),
    );
    const response = await llm.chat({
      system: 'Be short',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Look' },
            { type: 'image', mediaType: 'image/png', data: 'AAAA' },
          ],
        },
        {
          role: 'assistant',
          content: [
            { type: 'text', text: 'Calling' },
            { type: 'tool-call', id: 'c0', name: 'find', input: { q: 'y' } },
          ],
        },
        {
          role: 'tool',
          content: [{ type: 'tool-result', id: 'c0', name: 'find', output: 'none', isError: true }],
        },
      ],
      tools: [
        { name: 'find', description: 'Finds', parameters: { type: 'object' } },
        { name: 'list', description: 'Lists' },
      ],
      toolChoice: { name: 'find' },
      maxTokens: 30,
      temperature: 0.2,
      topP: 0.9,
      stop: ['END'],
    });
    expect(response.finish).toBe('tool-calls');
    expect(response.model).toBe('gpt-x-2026');
    expect(response.toolCalls).toEqual([
      { id: 'c1', name: 'find', input: { q: 'x' } },
      { id: 'c2', name: 'list', input: {} },
    ]);
    expect(bodies.at(-1)).toEqual({
      model: 'gpt-x',
      messages: [
        { role: 'system', content: 'Be short' },
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Look' },
            { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
          ],
        },
        {
          role: 'assistant',
          content: 'Calling',
          tool_calls: [
            { id: 'c0', type: 'function', function: { name: 'find', arguments: '{"q":"y"}' } },
          ],
        },
        { role: 'tool', tool_call_id: 'c0', content: 'Error: none' },
      ],
      tools: [
        {
          type: 'function',
          function: { name: 'find', description: 'Finds', parameters: { type: 'object' } },
        },
        {
          type: 'function',
          function: {
            name: 'list',
            description: 'Lists',
            parameters: { type: 'object', properties: {} },
          },
        },
      ],
      tool_choice: { type: 'function', function: { name: 'find' } },
      max_completion_tokens: 30,
      temperature: 0.2,
      top_p: 0.9,
      stop: ['END'],
    });
  });

  it('[3.2.2] asks for structured output with a strict JSON schema', async () => {
    const llm = await opened();
    answers.set('/chat/completions', () => completion({ content: '{"a":1}' }, 'stop'));
    const schema = {
      type: 'object',
      properties: { a: { type: 'number' } },
      required: ['a'],
      additionalProperties: false,
    };
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'A?' }],
      output: { name: 'answer', schema },
    });
    expect(response.output).toEqual({ a: 1 });
    expect(response.usage).toEqual({ inputTokens: 7, outputTokens: 2 });
    expect(bodies.at(-1)?.['response_format']).toEqual({
      type: 'json_schema',
      json_schema: { name: 'answer', schema, strict: true },
    });
    answers.set('/chat/completions', () => completion({ content: 'x' }, 'content_filter'));
    expect((await llm.chat({ messages: [{ role: 'user', content: 'A?' }] })).finish).toBe(
      'content-filter',
    );
    answers.set('/chat/completions', () => completion({ content: 'x' }, 'weird'));
    expect((await llm.chat({ messages: [{ role: 'user', content: 'A?' }] })).finish).toBe('other');
  });

  it('[3.2.3] streams text and tool calls in pieces, with the usage of the last chunk', async () => {
    const llm = await opened();
    const chunk = (choices: unknown[], extra: Record<string, unknown> = {}): string =>
      `data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 0, model: 'gpt-x-2026', choices, ...extra })}\n\n`;
    answers.set('/chat/completions', () =>
      [
        chunk([{ index: 0, delta: { role: 'assistant', content: 'Hel' }, finish_reason: null }]),
        chunk([{ index: 0, delta: { content: 'lo' }, finish_reason: null }]),
        chunk([
          {
            index: 0,
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'c1',
                  type: 'function',
                  function: { name: 'find', arguments: '{"q"' },
                },
              ],
            },
            finish_reason: null,
          },
        ]),
        chunk([
          {
            index: 0,
            delta: { tool_calls: [{ index: 0, function: { arguments: ':"x"}' } }] },
            finish_reason: 'tool_calls',
          },
        ]),
        chunk([], { usage: { prompt_tokens: 4, completion_tokens: 6, total_tokens: 10 } }),
        'data: [DONE]\n\n',
      ].join(''),
    );
    const texts: string[] = [];
    let done: unknown;
    for await (const piece of llm.stream({
      messages: [{ role: 'user', content: 'Hi' }],
      tools: [{ name: 'find', description: 'Finds' }],
    })) {
      if (piece.type === 'text') {
        texts.push(piece.text);
      } else if (piece.type === 'done') {
        done = piece.response;
      }
    }
    expect(texts).toEqual(['Hel', 'lo']);
    expect(done).toMatchObject({
      model: 'gpt-x-2026',
      text: 'Hello',
      toolCalls: [{ id: 'c1', name: 'find', input: { q: 'x' } }],
      finish: 'tool-calls',
      usage: { inputTokens: 4, outputTokens: 6 },
    });
    expect(bodies.at(-1)).toMatchObject({ stream: true, stream_options: { include_usage: true } });
  });

  it('[3.2.4] embeds in parts of the provider, in the order of the inputs', async () => {
    const llm = await opened();
    answers.set('/embeddings', (body) => {
      const input = body['input'] as string[];
      return JSON.stringify({
        object: 'list',
        model: 'emb-x-1',
        data: input
          .map((text, index) => ({ object: 'embedding', index, embedding: [text.length, index] }))
          .reverse(),
        usage: { prompt_tokens: input.length, total_tokens: input.length },
      });
    });
    answers.set('/models', () => JSON.stringify({ object: 'list', data: [] }));
    await llm.ping();
    const inputs = Array.from({ length: 2050 }, (_, index) => 'x'.repeat((index % 3) + 1));
    const response = await llm.embed({ inputs, dimensions: 2 });
    expect(response.model).toBe('emb-x-1');
    expect(response.inputTokens).toBe(2050);
    expect(response.vectors.slice(0, 3)).toEqual([
      [1, 0],
      [2, 1],
      [3, 2],
    ]);
    expect(response.vectors[2048]).toEqual([3, 0]);
    expect(bodies.at(-1)).toMatchObject({
      model: 'emb-x',
      dimensions: 2,
      encoding_format: 'float',
    });
  });

  it('[3.2.5] sends images by URL, PDFs and the effort; reads reasoning and the token details', async () => {
    const llm = await opened();
    answers.set('/chat/completions', () =>
      JSON.stringify({
        id: 'x',
        object: 'chat.completion',
        created: 0,
        model: 'gpt-x-2026',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'Done', reasoning_content: 'Let me see' },
            finish_reason: 'stop',
          },
        ],
        usage: {
          prompt_tokens: 10,
          completion_tokens: 6,
          total_tokens: 16,
          prompt_tokens_details: { cached_tokens: 4 },
          completion_tokens_details: { reasoning_tokens: 3 },
        },
      }),
    );
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'image', url: 'https://example.com/a.png' },
            { type: 'file', mediaType: 'application/pdf', data: 'JVBE', name: 'a.pdf' },
          ],
        },
      ],
      reasoning: { effort: 'low' },
      promptCache: true,
    });
    expect(response.reasoning).toBe('Let me see');
    expect(response.text).toBe('Done');
    expect(response.usage).toEqual({
      inputTokens: 10,
      outputTokens: 6,
      cachedInputTokens: 4,
      reasoningTokens: 3,
    });
    expect(bodies.at(-1)).toMatchObject({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'image_url', image_url: { url: 'https://example.com/a.png' } },
            {
              type: 'file',
              file: { file_data: 'data:application/pdf;base64,JVBE', filename: 'a.pdf' },
            },
          ],
        },
      ],
      reasoning_effort: 'low',
    });
    expect(llm.hasFileUrls).toBe(false);
    await expect(
      llm.chat({
        messages: [
          {
            role: 'user',
            content: [{ type: 'file', mediaType: 'application/pdf', url: 'https://x.io/a.pdf' }],
          },
        ],
      }),
    ).rejects.toThrow(DeveloperError);
    await expect(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: { budgetTokens: 2048 } }),
    ).rejects.toThrow(DeveloperError);
  });

  it('[3.2.6] maxRetries reaches the client; built-in tools need the Responses API', async () => {
    const llm = LlmOpenai.create('retries')
      .configure({ model: 'gpt-x', apiKey: 'none', baseUrl: url, maxRetries: 0 })
      .native({ maxRetries: 5 })
      .attach();
    await llm.connect();
    expect(llm.native.maxRetries).toBe(0);
    const searching = LlmOpenai.create('searching')
      .configure({ model: 'gpt-x', apiKey: 'none', baseUrl: url, webSearch: true })
      .attach();
    await expect(searching.connect()).rejects.toThrow(DeveloperError);
  });

  /** An open model on the Responses API of the fake server. */
  const responding = async (): Promise<LlmOpenai> => {
    const llm = LlmOpenai.create('responses')
      .configure({
        model: 'gpt-x',
        apiKey: 'none',
        baseUrl: url,
        api: 'responses',
        webSearch: true,
        fileSearchStores: ['vs_1'],
      })
      .native({ maxRetries: 0 })
      .attach();
    await llm.connect();
    return llm;
  };

  /** A response of the Responses API. */
  const response = (
    output: unknown[],
    extra: Record<string, unknown> = {},
  ): Record<string, unknown> => ({
    id: 'resp_1',
    object: 'response',
    created_at: 0,
    model: 'gpt-x-2026',
    status: 'completed',
    output,
    usage: {
      input_tokens: 12,
      output_tokens: 8,
      total_tokens: 20,
      input_tokens_details: { cached_tokens: 5 },
      output_tokens_details: { reasoning_tokens: 2 },
    },
    ...extra,
  });

  it('[3.2.7] the Responses API: instructions, input items, built-in tools and the answer', async () => {
    const llm = await responding();
    expect(llm.hasFileUrls).toBe(true);
    answers.set('/responses', () =>
      JSON.stringify(
        response([
          { type: 'reasoning', id: 'rs_1', summary: [{ type: 'summary_text', text: 'Thinking' }] },
          { type: 'web_search_call', id: 'ws_1', status: 'completed' },
          {
            type: 'message',
            id: 'msg_1',
            role: 'assistant',
            status: 'completed',
            content: [{ type: 'output_text', text: 'Calling', annotations: [] }],
          },
          {
            type: 'function_call',
            id: 'fc_1',
            call_id: 'c1',
            name: 'find',
            arguments: '{"q":"x"}',
          },
        ]),
      ),
    );
    const schema = {
      type: 'object',
      properties: { a: { type: 'number' } },
      required: ['a'],
      additionalProperties: false,
    };
    const answer = await llm.chat({
      system: 'Be short',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Look' },
            { type: 'image', mediaType: 'image/png', data: 'AAAA' },
            { type: 'file', mediaType: 'application/pdf', url: 'https://x.io/a.pdf' },
          ],
        },
        {
          role: 'assistant',
          content: [
            { type: 'reasoning', text: 'Before' },
            { type: 'text', text: 'Calling' },
            { type: 'tool-call', id: 'c0', name: 'find', input: { q: 'y' } },
          ],
        },
        {
          role: 'tool',
          content: [{ type: 'tool-result', id: 'c0', name: 'find', output: 'none' }],
        },
      ],
      tools: [{ name: 'find', description: 'Finds', parameters: { type: 'object' } }],
      toolChoice: { name: 'find' },
      maxTokens: 30,
      temperature: 0.2,
      output: { name: 'answer', schema },
      reasoning: { effort: 'high' },
    });
    expect(answer).toMatchObject({
      model: 'gpt-x-2026',
      reasoning: 'Thinking',
      text: 'Calling',
      toolCalls: [{ id: 'c1', name: 'find', input: { q: 'x' } }],
      finish: 'tool-calls',
      usage: { inputTokens: 12, outputTokens: 8, cachedInputTokens: 5, reasoningTokens: 2 },
    });
    expect(bodies.at(-1)).toEqual({
      model: 'gpt-x',
      instructions: 'Be short',
      input: [
        {
          role: 'user',
          content: [
            { type: 'input_text', text: 'Look' },
            { type: 'input_image', image_url: 'data:image/png;base64,AAAA', detail: 'auto' },
            { type: 'input_file', file_url: 'https://x.io/a.pdf' },
          ],
        },
        { role: 'assistant', content: 'Calling' },
        { type: 'function_call', call_id: 'c0', name: 'find', arguments: '{"q":"y"}' },
        { type: 'function_call_output', call_id: 'c0', output: 'none' },
      ],
      tools: [
        {
          type: 'function',
          name: 'find',
          description: 'Finds',
          parameters: { type: 'object' },
          strict: false,
        },
        { type: 'web_search' },
        { type: 'file_search', vector_store_ids: ['vs_1'] },
      ],
      tool_choice: { type: 'function', name: 'find' },
      max_output_tokens: 30,
      temperature: 0.2,
      text: { format: { type: 'json_schema', name: 'answer', schema, strict: true } },
      reasoning: { effort: 'high', summary: 'auto' },
    });
    answers.set('/responses', () =>
      JSON.stringify(
        response([], { status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' } }),
      ),
    );
    expect((await llm.chat({ messages: [{ role: 'user', content: 'A?' }] })).finish).toBe('length');
    await expect(
      llm.chat({ messages: [{ role: 'user', content: 'A?' }], stop: ['END'] }),
    ).rejects.toThrow(DeveloperError);
  });

  it('[3.2.8] the Responses API streams the reasoning summary and the text', async () => {
    const llm = await responding();
    const event = (type: string, extra: Record<string, unknown>): string =>
      `event: ${type}\ndata: ${JSON.stringify({ type, sequence_number: 0, ...extra })}\n\n`;
    answers.set('/responses', () =>
      [
        event('response.reasoning_summary_text.delta', {
          item_id: 'rs_1',
          output_index: 0,
          summary_index: 0,
          delta: 'Hm',
        }),
        event('response.output_text.delta', {
          item_id: 'msg_1',
          output_index: 1,
          content_index: 0,
          delta: 'Hel',
        }),
        event('response.output_text.delta', {
          item_id: 'msg_1',
          output_index: 1,
          content_index: 0,
          delta: 'lo',
        }),
        event('response.completed', {
          response: response([
            { type: 'reasoning', id: 'rs_1', summary: [{ type: 'summary_text', text: 'Hm' }] },
            {
              type: 'message',
              id: 'msg_1',
              role: 'assistant',
              status: 'completed',
              content: [{ type: 'output_text', text: 'Hello', annotations: [] }],
            },
          ]),
        }),
      ].join(''),
    );
    const chunks: LlmChunk[] = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    expect(chunks.slice(0, 3)).toEqual([
      { type: 'reasoning', text: 'Hm' },
      { type: 'text', text: 'Hel' },
      { type: 'text', text: 'lo' },
    ]);
    expect(chunks.at(-1)).toMatchObject({
      type: 'done',
      response: { text: 'Hello', reasoning: 'Hm', finish: 'stop' },
    });
    expect(bodies.at(-1)).toMatchObject({ stream: true });
  });

  it('[3.2.9] sends wav and mp3 recordings as input_audio; the Responses API takes none', async () => {
    const llm = await opened();
    expect(llm.audioTypes).toEqual([
      'audio/wav',
      'audio/x-wav',
      'audio/wave',
      'audio/mpeg',
      'audio/mp3',
    ]);
    expect(llm.hasAudioUrls).toBe(false);
    answers.set('/chat/completions', () => completion({ content: 'Heard' }, 'stop'));
    const answer = await llm.chat({
      model: 'gpt-4o-audio-preview',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Transcribe' },
            { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' },
            { type: 'audio', mediaType: 'audio/mpeg', data: 'SUQz' },
          ],
        },
      ],
    });
    expect(answer.text).toBe('Heard');
    expect((bodies.at(-1)?.['messages'] as unknown[])[0]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: 'Transcribe' },
        { type: 'input_audio', input_audio: { data: 'UklGRg==', format: 'wav' } },
        { type: 'input_audio', input_audio: { data: 'SUQz', format: 'mp3' } },
      ],
    });
    const count = bodies.length;
    const refused = async (content: unknown[]): Promise<void> => {
      await expect(
        llm.chat({ messages: [{ role: 'user', content }] } as Parameters<LlmOpenai['chat']>[0]),
      ).rejects.toThrow(DeveloperError);
    };
    await refused([{ type: 'audio', mediaType: 'audio/flac', data: 'ZkxhQw==' }]);
    await refused([{ type: 'audio', mediaType: 'audio/wav', url: 'https://x.io/a.wav' }]);
    const responses = await responding();
    expect(responses.audioTypes).toEqual([]);
    await expect(
      responses.chat({
        messages: [
          { role: 'user', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' }] },
        ],
      }),
    ).rejects.toThrow(DeveloperError);
    expect(bodies.length).toBe(count);
  });

  it('[3.2.10] computer use: the tool, its calls as typed tool calls, the screenshot back', async () => {
    const options = {
      model: 'computer-use-preview',
      apiKey: 'none',
      baseUrl: url,
      api: 'responses',
      computerUse: { displayWidth: 1280, displayHeight: 800, environment: 'browser' },
    } as const;
    const llm = LlmOpenai.create('computer').configure(options).native({ maxRetries: 0 }).attach();
    await llm.connect();
    answers.set('/responses', () =>
      JSON.stringify(
        response([
          { type: 'reasoning', id: 'rs_1', summary: [] },
          {
            type: 'computer_call',
            id: 'cu_1',
            call_id: 'call_1',
            status: 'completed',
            action: { type: 'click', button: 'left', x: 10, y: 20 },
            pending_safety_checks: [
              { id: 'sc_1', code: 'malicious_instructions', message: 'Careful' },
            ],
          },
        ]),
      ),
    );
    const first = await llm.chat({ messages: [{ role: 'user', content: 'Open the docs' }] });
    expect(bodies.at(-1)).toMatchObject({
      model: 'computer-use-preview',
      tools: [
        {
          type: 'computer_use_preview',
          display_width: 1280,
          display_height: 800,
          environment: 'browser',
        },
      ],
    });
    expect(first.finish).toBe('tool-calls');
    const [call] = first.toolCalls;
    expect(call?.name).toBe(openaiComputer.toolName);
    const computer = call === undefined ? undefined : openaiComputer.callOf(call);
    expect(computer).toEqual({
      actions: [{ type: 'click', button: 'left', x: 10, y: 20 }],
      safetyChecks: [{ id: 'sc_1', code: 'malicious_instructions', message: 'Careful' }],
      itemId: 'cu_1',
    });
    expect(openaiComputer.callOf({ id: 'x', name: 'find', input: {} })).toBeUndefined();
    if (call === undefined || computer === undefined) {
      return;
    }
    answers.set('/responses', () =>
      JSON.stringify(
        response([
          {
            type: 'computer_call',
            id: 'cu_2',
            call_id: 'call_2',
            status: 'completed',
            actions: [
              { type: 'type', text: 'leyyo' },
              { type: 'keypress', keys: ['ENTER'] },
              { type: 'scroll', x: 1, y: 2, scroll_x: 0, scroll_y: 300 },
              { type: 'double_click', x: 3, y: 4, keys: null },
              {
                type: 'drag',
                path: [
                  { x: 0, y: 0 },
                  { x: 5, y: 5 },
                ],
              },
              { type: 'move', x: 6, y: 7 },
              { type: 'screenshot' },
              { type: 'wait' },
            ],
            pending_safety_checks: [],
          },
        ]),
      ),
    );
    const second = await llm.chat({
      messages: [
        { role: 'user', content: 'Open the docs' },
        first.message,
        {
          role: 'tool',
          content: [
            openaiComputer.resultOf(
              call,
              { type: 'image', mediaType: 'image/png', data: 'iVBO' },
              computer.safetyChecks,
            ),
          ],
        },
      ],
    });
    expect((bodies.at(-1)?.['input'] as unknown[]).slice(1)).toEqual([
      { type: 'reasoning', id: 'rs_1', summary: [] },
      {
        type: 'computer_call',
        id: 'cu_1',
        call_id: 'call_1',
        action: { type: 'click', button: 'left', x: 10, y: 20 },
        pending_safety_checks: [{ id: 'sc_1', code: 'malicious_instructions', message: 'Careful' }],
        status: 'completed',
      },
      {
        type: 'computer_call_output',
        call_id: 'call_1',
        output: { type: 'computer_screenshot', image_url: 'data:image/png;base64,iVBO' },
        acknowledged_safety_checks: [
          { id: 'sc_1', code: 'malicious_instructions', message: 'Careful' },
        ],
      },
    ]);
    const next = second.toolCalls[0];
    expect(next === undefined ? undefined : openaiComputer.callOf(next)?.actions).toEqual([
      { type: 'type', text: 'leyyo' },
      { type: 'keypress', keys: ['ENTER'] },
      { type: 'scroll', x: 1, y: 2, scrollX: 0, scrollY: 300 },
      { type: 'double-click', x: 3, y: 4 },
      {
        type: 'drag',
        path: [
          { x: 0, y: 0 },
          { x: 5, y: 5 },
        ],
      },
      { type: 'move', x: 6, y: 7 },
      { type: 'screenshot' },
      { type: 'wait' },
    ]);
    const count = bodies.length;
    await expect(
      llm.chat({
        messages: [
          { role: 'user', content: 'Open the docs' },
          first.message,
          {
            role: 'tool',
            content: [{ type: 'tool-result', id: 'call_1', name: 'computer', output: 'done' }],
          },
        ],
      }),
    ).rejects.toThrow(DeveloperError);
    await expect(
      llm.chat({
        messages: [{ role: 'user', content: 'Hi' }],
        tools: [{ name: openaiComputer.toolName, description: 'Clash' }],
      }),
    ).rejects.toThrow(DeveloperError);
    expect(bodies.length).toBe(count);
    if (next === undefined) {
      return;
    }
    await llm.chat({
      messages: [
        { role: 'user', content: 'Open the docs' },
        second.message,
        {
          role: 'tool',
          content: [openaiComputer.resultOf(next, { type: 'image', url: 'https://x.io/s.png' })],
        },
      ],
    });
    const sent = bodies.at(-1)?.['input'] as Record<string, unknown>[];
    expect(sent[1]).toMatchObject({ type: 'computer_call', id: 'cu_2', call_id: 'call_2' });
    expect((sent[1]?.['actions'] as unknown[])[2]).toEqual({
      type: 'scroll',
      x: 1,
      y: 2,
      scroll_x: 0,
      scroll_y: 300,
    });
    expect(sent[2]).toEqual({
      type: 'computer_call_output',
      call_id: 'call_2',
      output: { type: 'computer_screenshot', image_url: 'https://x.io/s.png' },
    });
  });

  it('[3.2.11] computer use needs the Responses API and a valid display', async () => {
    const make = (name: string, options: Record<string, unknown>): LlmOpenai =>
      LlmOpenai.create(name)
        .configure({ model: 'computer-use-preview', apiKey: 'none', baseUrl: url, ...options })
        .attach();
    const display = { displayWidth: 1024, displayHeight: 768, environment: 'mac' };
    await expect(make('chat-computer', { computerUse: display }).connect()).rejects.toThrow(
      DeveloperError,
    );
    for (const computerUse of [
      { ...display, displayWidth: 0 },
      { ...display, displayHeight: 1.5 },
      { ...display, environment: 'amiga' },
    ]) {
      await expect(
        make('bad-computer', { api: 'responses', computerUse }).connect(),
      ).rejects.toThrow(DeveloperError);
      llms.$testReset();
    }
    await expect(
      make('good-computer', { api: 'responses', computerUse: display }).connect(),
    ).resolves.toBeUndefined();
  });
});

describe('[3.3] en texts', () => {
  it('[3.3.1] every value of every literal has a text', () => {
    const texts = en as Record<string, Record<string, string> | undefined>;
    expect(Object.keys(texts['leyyo.llm.openai.OpenaiApi'] ?? {}).sort()).toEqual(
      [...OpenaiApiItems].sort(),
    );
  });

  it('[3.3.2] every computer environment has a text', () => {
    const texts = en as Record<string, Record<string, string> | undefined>;
    expect(Object.keys(texts['leyyo.llm.openai.OpenaiComputerEnvironment'] ?? {}).sort()).toEqual(
      [...OpenaiComputerEnvironmentItems].sort(),
    );
  });
});

describe('[3.4] refusals, strict schemas and errors', () => {
  const answers = new Map<string, () => string>();
  const bodies: Record<string, unknown>[] = [];
  let server: TestHttpServer;
  let url = '';

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      const parsed = bodyOf(request);
      bodies.push(parsed);
      const path = request.url.replace(/^\/v1/, '');
      const answer = answers.get(path)?.() ?? '{}';
      response.setHeader(
        'content-type',
        parsed['stream'] === true ? 'text/event-stream' : 'application/json',
      );
      response.end(answer);
    });
    url = `${server.url}/v1`;
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    llms.$testReset();
    answers.clear();
  });

  const opened = async (api?: 'responses'): Promise<LlmOpenai> => {
    const llm = LlmOpenai.create(api ?? 'refusing')
      .configure({
        model: 'gpt-x',
        apiKey: 'none',
        baseUrl: url,
        ...(api === undefined ? {} : { api }),
      })
      .native({ maxRetries: 0 })
      .attach();
    await llm.connect();
    return llm;
  };

  const completion = (message: Record<string, unknown>, finish: string): string =>
    JSON.stringify({
      id: 'x',
      object: 'chat.completion',
      created: 0,
      model: 'gpt-x',
      choices: [{ index: 0, message: { role: 'assistant', ...message }, finish_reason: finish }],
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    });
  const sse = (events: unknown[]): string =>
    events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('') + 'data: [DONE]\n\n';
  const chunk = (delta: Record<string, unknown>, finish: string | null = null): unknown => ({
    id: 'x',
    object: 'chat.completion.chunk',
    created: 0,
    model: 'gpt-x',
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
  const ASK = { messages: [{ role: 'user' as const, content: 'A?' }] };

  it('[3.4.1] a refusal of structured output is the text, content-filter and no output', async () => {
    const llm = await opened();
    answers.set('/chat/completions', () =>
      completion({ content: null, refusal: 'I cannot help' }, 'stop'),
    );
    const output = { schema: { type: 'object' } };
    const response = await llm.chat({ ...ASK, output });
    expect(response).toMatchObject({ text: 'I cannot help', finish: 'content-filter' });
    expect(response.output).toBeUndefined();
    answers.set('/chat/completions', () =>
      sse([
        chunk({ role: 'assistant', refusal: 'I can' }),
        chunk({ refusal: 'not help' }),
        chunk({}, 'stop'),
      ]),
    );
    const texts: string[] = [];
    let done: LlmChunk | undefined;
    for await (const piece of llm.stream({ ...ASK, output })) {
      if (piece.type === 'text') {
        texts.push(piece.text);
      } else {
        done = piece;
      }
    }
    expect(texts).toEqual(['I can', 'not help']);
    expect(done).toMatchObject({
      type: 'done',
      response: { text: 'I cannot help', finish: 'content-filter' },
    });
  });

  it('[3.4.2] strict only for a schema strict mode takes', async () => {
    const llm = await opened();
    answers.set('/chat/completions', () => completion({ content: '{"a":1}' }, 'stop'));
    const strictOf = async (schema: Record<string, unknown>): Promise<unknown> => {
      await llm.chat({ ...ASK, output: { schema } });
      return (bodies.at(-1)?.['response_format'] as { json_schema: { strict: unknown } })
        .json_schema.strict;
    };
    // What z.toJSONSchema gives for .nullable(), .optional() and an optional field deeper in.
    const object = (
      properties: Record<string, unknown>,
      required: string[],
    ): Record<string, unknown> => ({
      type: 'object',
      properties,
      required,
      additionalProperties: false,
    });
    const Strict = object({ a: { type: 'number' }, b: { type: ['string', 'null'] } }, ['a', 'b']);
    const Optional = object({ a: { type: 'number' }, b: { type: 'string' } }, ['a']);
    const Nested = object(
      {
        a: { type: 'number' },
        list: { type: 'array', items: object({ c: { type: 'string' } }, []) },
      },
      ['a', 'list'],
    );
    expect(await strictOf(Strict)).toBe(true);
    expect(await strictOf(Optional)).toBe(false);
    expect(await strictOf(Nested)).toBe(false);
    expect(await strictOf({ type: 'object', properties: { a: { type: 'number' } } })).toBe(false);
    const responses = await opened('responses');
    answers.set(
      '/responses',
      () =>
        '{"id":"r","object":"response","model":"gpt-x","status":"completed","output":[{"type":"message","id":"m","role":"assistant","status":"completed","content":[{"type":"output_text","text":"{}","annotations":[]}]}]}',
    );
    await responses.chat({ ...ASK, output: { schema: Optional } });
    expect(bodies.at(-1)?.['text']).toMatchObject({ format: { strict: false } });
  });

  it('[3.4.3] errors of a stream without a status by their type; bad arguments fail', async () => {
    const llm = await opened();
    const seen: unknown[] = [];
    const streamed = async (): Promise<unknown> => {
      try {
        for await (const piece of llm.stream(ASK)) {
          seen.push(piece);
        }
      } catch (e) {
        return e;
      }
      return undefined;
    };
    const failing = (type: string, code: string | null = null): string =>
      `data: ${JSON.stringify(chunk({ content: 'a' }))}\n\ndata: ${JSON.stringify({ error: { message: 'x', type, code } })}\n\n`;
    answers.set('/chat/completions', () => failing('server_error'));
    expect(await streamed()).toBeInstanceOf(LlmUnavailableError);
    answers.set('/chat/completions', () => failing('requests', 'rate_limit_exceeded'));
    expect(await streamed()).toBeInstanceOf(LlmQuotaError);
    answers.set('/chat/completions', () => failing('invalid_request_error'));
    expect(await streamed()).toBeInstanceOf(LlmRequestError);
    answers.set('/chat/completions', () =>
      sse([
        chunk({
          tool_calls: [{ index: 0, id: 'c1', function: { name: 'find', arguments: '{"q":' } }],
        }),
        chunk({}, 'length'),
      ]),
    );
    const truncated = await streamed();
    expect(truncated).toBeInstanceOf(LlmOutputError);
    expect((truncated as LlmOutputError).params).toMatchObject({ reason: 'tool-arguments' });
    const quota = llm.mapError(
      openai.APIError.generate(
        429,
        { error: { message: 'x' } },
        'x',
        new Headers({ 'retry-after-ms': '250' }),
      ),
    );
    expect(quota.params).toMatchObject({ retryAfterMs: 250 });
    expect(llm.mapError(new openai.APIConnectionTimeoutError())).toBeInstanceOf(LlmTimeoutError);
  });

  it('[3.4.4] a stream that ends without its finish reason is cut, never a finished answer', async () => {
    const llm = await opened();
    // A proxy closed the body halfway: no finish reason, no [DONE].
    answers.set(
      '/chat/completions',
      () => `data: ${JSON.stringify(chunk({ content: 'Hel' }))}\n\n`,
    );
    const cut = await testTool.rejectionOf(chunksOf(llm.stream(ASK)));
    expect(cut).toBeInstanceOf(LlmProviderError);
    expect((cut as LlmProviderError).params).toMatchObject({ op: 'stream', reason: 'truncated' });
    const responses = await opened('responses');
    answers.set(
      '/responses',
      () =>
        `data: ${JSON.stringify({ type: 'response.output_text.delta', delta: 'Hel', item_id: 'm', output_index: 0, content_index: 0, sequence_number: 1 })}\n\n`,
    );
    const cutResponse = await testTool.rejectionOf(chunksOf(responses.stream(ASK)));
    expect((cutResponse as LlmProviderError).params).toMatchObject({ reason: 'truncated' });
  });

  it('[3.4.5] tool calls: a new id at the same index is a new call; a name sent again is not doubled', async () => {
    const llm = await opened();
    const call = (id: string | undefined, name: string | undefined, args: string): unknown =>
      chunk({
        tool_calls: [
          {
            index: 0,
            ...(id === undefined ? {} : { id }),
            function: { ...(name === undefined ? {} : { name }), arguments: args },
          },
        ],
      });
    // Two calls, both numbered 0, one per chunk.
    answers.set('/chat/completions', () =>
      sse([call('c1', 'a', '{"a":1}'), call('c2', 'b', '{"b":2}'), chunk({}, 'tool_calls')]),
    );
    const two = (await chunksOf(llm.stream(ASK))).at(-1);
    expect(two).toMatchObject({
      response: {
        toolCalls: [
          { id: 'c1', name: 'a', input: { a: 1 } },
          { id: 'c2', name: 'b', input: { b: 2 } },
        ],
      },
    });
    // A compatible server that sends the whole name (and the id) in every piece.
    answers.set('/chat/completions', () =>
      sse([call('c1', 'find', '{"q":'), call('c1', 'find', '"x"}'), chunk({}, 'tool_calls')]),
    );
    const one = (await chunksOf(llm.stream(ASK))).at(-1);
    expect(one).toMatchObject({
      response: { toolCalls: [{ id: 'c1', name: 'find', input: { q: 'x' } }] },
    });
    expect(one?.type === 'done' ? one.response.toolCalls : []).toHaveLength(1);
    // The pieces of OpenAI itself: the name once, then the arguments without an id.
    answers.set('/chat/completions', () =>
      sse([
        call('c1', 'find', '{"q":'),
        call(undefined, undefined, '"y"}'),
        chunk({}, 'tool_calls'),
      ]),
    );
    expect((await chunksOf(llm.stream(ASK))).at(-1)).toMatchObject({
      response: { toolCalls: [{ id: 'c1', name: 'find', input: { q: 'y' } }] },
    });
  });

  it('[3.4.6] a server that stalls after its headers times out and sees the request closed; so does a stream the caller leaves', async () => {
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
        response.write(`data: ${JSON.stringify(chunk({ content: 'Hel' }))}\n\n`);
      } else {
        response.flushHeaders();
      }
      return undefined;
    });
    try {
      const llm = LlmOpenai.create('stalling')
        .configure({
          model: 'gpt-x',
          apiKey: 'none',
          baseUrl: stalling.url,
          timeoutMs: 300,
          streamIdleTimeoutMs: 300,
          pingTimeoutMs: 300,
        })
        .native({ maxRetries: 0 })
        .attach();
      await llm.connect();
      const chat = await testTool.rejectionOf(llm.chat(ASK));
      expect(chat).toBeInstanceOf(LlmTimeoutError);
      expect((chat as LlmTimeoutError).params).toMatchObject({ op: 'chat', timeoutMs: 300 });
      const ping = await testTool.rejectionOf(llm.ping());
      expect((ping as LlmTimeoutError).params).toMatchObject({ op: 'ping', timeoutMs: 300 });
      const stream = await testTool.rejectionOf(chunksOf(llm.stream(ASK)));
      expect((stream as LlmTimeoutError).params).toMatchObject({ op: 'stream', timeoutMs: 300 });
      await vi.waitFor(() => {
        expect(closed).toEqual(expect.arrayContaining(['/chat/completions', '/models', 'stream']));
      });
      // A caller that stops after the first chunk: the provider's request ends at once.
      closed.length = 0;
      const patient = LlmOpenai.create('leaving')
        .configure({ model: 'gpt-x', apiKey: 'none', baseUrl: stalling.url })
        .native({ maxRetries: 0 })
        .attach();
      await patient.connect();
      for await (const piece of patient.stream(ASK)) {
        expect(piece).toEqual({ type: 'text', text: 'Hel' });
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

describe('[3.5] sealed fields', () => {
  it('[3.5.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmOpenaiConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    expect(sealed).toEqual(['api', 'apiKey', 'baseUrl', 'organization', 'project']);
  });
});
