import type { ServerResponse } from 'node:http';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, DeveloperError, envSource, registry, Sealed } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmCancelledError,
  LlmOutputError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmUnavailableError,
  llms,
  type LlmChatResponse,
  type LlmChunk,
  LlmTimeoutError,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import { LLM_OLLAMA_CONFIG, LlmOllama, LlmOllamaConfig, ollama } from '@leyyo/llm-ollama';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against a server when LLM_OLLAMA_BASE_URL is set (`http://localhost:11434` of my-ollama);
// skipped otherwise.
const env = testTool.envOf('LLM_OLLAMA');
const url = env['baseUrl'];
const model = env['model'] ?? 'qwen2.5:1.5b';
const embeddingModel = env['embeddingModel'] ?? 'all-minilm';

describe.skipIf(url === undefined)('[2] the shared suite on Ollama', () => {
  llmSuite(2, {
    attach: (name) =>
      LlmOllama.create(name).configure({ model, embeddingModel, baseUrl: url }).attach(),
  });
});

describe('[3.1] Ollama', () => {
  const closed: string[] = [];
  let server: TestHttpServer;
  let host = '';

  const json = (response: ServerResponse, status: number, body: unknown): void => {
    response.statusCode = status;
    response.setHeader('content-type', 'application/json');
    response.end(JSON.stringify(body));
  };

  const chatAnswer = (body: Record<string, unknown>): Record<string, unknown> => ({
    model: body['model'],
    created_at: '2026-11-07T00:00:00Z',
    message: { role: 'assistant', content: '{"city":"Paris"}' },
    done: true,
    done_reason: 'stop',
    prompt_eval_count: 7,
    eval_count: 4,
  });

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      const path = request.url;
      const body = bodyOf(request);
      const name = body['model'];
      if (path === '/api/tags') {
        json(response, 200, { models: [] });
      } else if (name === 'missing') {
        json(response, 404, { error: "model 'missing' not found" });
      } else if (name === 'broken') {
        json(response, 500, { error: 'boom' });
      } else if (name === 'slow') {
        const timer = setTimeout(() => {
          json(response, 200, chatAnswer(body));
        }, 300);
        response.on('close', () => {
          if (!response.writableEnded) {
            clearTimeout(timer);
            closed.push(String((body['messages'] as { content: string }[])[0]?.content));
          }
        });
      } else if (path === '/api/embed') {
        json(response, 200, {
          model: name,
          embeddings: (body['input'] as string[]).map((_, index) => [index, 1]),
          prompt_eval_count: 6,
        });
      } else if (name === 'tools') {
        json(response, 200, {
          ...chatAnswer(body),
          message: {
            role: 'assistant',
            content: '',
            tool_calls: [
              { function: { name: 'get_weather', arguments: { city: 'Paris' } } },
              { id: 'call_x', function: { name: 'get_weather', arguments: { city: 'Rome' } } },
            ],
          },
        });
      } else if (name === 'bad-tools') {
        json(response, 200, {
          ...chatAnswer(body),
          message: {
            role: 'assistant',
            content: '',
            tool_calls: [{ function: { name: 'get_weather', arguments: '{"city":' } }],
          },
        });
      } else if (name === 'thinker' && body['stream'] === true) {
        response.setHeader('content-type', 'application/x-ndjson');
        const chunk = (thinking: string, content: string, done: boolean): string =>
          JSON.stringify({
            ...chatAnswer(body),
            message: { role: 'assistant', content, thinking },
            done,
          }) + '\n';
        response.end(chunk('Hm', '', false) + chunk('', 'Ok', false) + chunk('', '', true));
      } else if (name === 'thinker') {
        json(response, 200, {
          ...chatAnswer(body),
          message: { role: 'assistant', content: 'Ok', thinking: 'Let me think' },
        });
      } else if (body['stream'] === true) {
        response.setHeader('content-type', 'application/x-ndjson');
        const chunk = (content: string, done: boolean): string =>
          JSON.stringify({
            ...chatAnswer(body),
            message: { role: 'assistant', content },
            done,
            ...(done ? { done_reason: 'length' } : { done_reason: '' }),
          }) + '\n';
        response.end(chunk('one ', false) + chunk('two', false) + chunk('', true));
      } else {
        json(response, 200, chatAnswer(body));
      }
    });
    host = server.url;
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
  });

  /** An attached, open model on the fake server. */
  const opened = async (name: string, chatModel = 'qwen'): Promise<LlmOllama> => {
    const llm = LlmOllama.create(name)
      .configure({ model: chatModel, embeddingModel: 'minilm', baseUrl: host })
      .attach();
    await llm.connect();
    return llm;
  };

  it('[3.1.1] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = LlmOllama.create('down')
      .configure({ model: 'qwen', baseUrl: 'http://127.0.0.1:1' })
      .attach();
    await llm.connect();
    expect(llm.native).toBeInstanceOf(ollama.Ollama);
    expect(llm.tech).toBe('ollama');
    await expect(llm.ping()).rejects.toThrow(LlmUnavailableError);
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hi' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });

  it('[3.1.2] maps the response errors by their status, and network errors', async () => {
    const llm = await opened('errors');
    const of = (status: number): unknown =>
      llm.mapError(Object.assign(new Error('x'), { name: 'ResponseError', status_code: status }));
    expect(of(401)).toBeInstanceOf(LlmAuthenticationError);
    expect(of(403)).toBeInstanceOf(LlmAuthenticationError);
    expect(of(429)).toBeInstanceOf(LlmQuotaError);
    expect(of(400)).toBeInstanceOf(LlmRequestError);
    expect(of(404)).toBeInstanceOf(LlmRequestError);
    // A slow call is a timeout of that call (504), never an unavailable server.
    expect(of(408)).toBeInstanceOf(LlmTimeoutError);
    expect(of(504)).toBeInstanceOf(LlmTimeoutError);
    expect(of(503)).toBeInstanceOf(LlmUnavailableError);
    expect(of(418)).toBeInstanceOf(LlmProviderError);
    const refused = Object.assign(new Error('x'), { code: 'ECONNREFUSED' });
    expect(llm.mapError(new TypeError('fetch failed'))).toBeInstanceOf(LlmUnavailableError);
    expect(llm.mapError(new Error('x', { cause: refused }))).toBeInstanceOf(LlmUnavailableError);
    expect(llm.mapError(new Error('other'))).toBeInstanceOf(LlmProviderError);
    expect(llm.mapError('text')).toBeInstanceOf(LlmProviderError);
    await expect(
      llm.chat({ model: 'missing', messages: [{ role: 'user', content: 'Hi' }] }),
    ).rejects.toThrow(LlmRequestError);
    await expect(
      llm.chat({ model: 'broken', messages: [{ role: 'user', content: 'Hi' }] }),
    ).rejects.toThrow(LlmUnavailableError);
  });

  it('[3.1.3] sends the messages, options, schema and forced tools; reads the answer', async () => {
    const llm = await opened('request');
    await llm.ping();
    expect(server.requests.at(-1)?.url).toBe('/api/tags');
    const weather = { name: 'get_weather', description: 'The weather of a city' };
    const response = await llm.chat({
      system: 'Be exact.',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Look' },
            { type: 'image', mediaType: 'image/png', data: 'aGk=' },
          ],
        },
        {
          role: 'assistant',
          content: [
            { type: 'text', text: 'Checking' },
            { type: 'tool-call', id: 'call_1', name: 'get_weather', input: { city: 'Paris' } },
          ],
        },
        {
          role: 'tool',
          content: [
            { type: 'tool-result', id: 'call_1', name: 'get_weather', output: 'Sunny' },
            {
              type: 'tool-result',
              id: 'call_2',
              name: 'get_weather',
              output: 'down',
              isError: true,
            },
          ],
        },
      ],
      tools: [weather],
      toolChoice: 'required',
      maxTokens: 20,
      temperature: 0.5,
      topP: 0.9,
      stop: ['END'],
      output: { schema: { type: 'object', properties: { city: { type: 'string' } } } },
    });
    expect(response.output).toEqual({ city: 'Paris' });
    expect(response.finish).toBe('stop');
    expect(response.usage).toEqual({ inputTokens: 7, outputTokens: 4 });
    const body = bodyOf(server.requests.at(-1));
    expect(server.requests.at(-1)?.url).toBe('/api/chat');
    expect(body).toMatchObject({
      model: 'qwen',
      stream: false,
      format: { type: 'object', properties: { city: { type: 'string' } } },
      options: { num_predict: 20, temperature: 0.5, top_p: 0.9, stop: ['END'] },
    });
    expect(body['messages']).toEqual([
      { role: 'system', content: 'Be exact.\n\nYou must answer by calling one of the tools.' },
      { role: 'user', content: 'Look', images: ['aGk='] },
      {
        role: 'assistant',
        content: 'Checking',
        tool_calls: [{ function: { name: 'get_weather', arguments: { city: 'Paris' } } }],
      },
      { role: 'tool', tool_name: 'get_weather', content: 'Sunny' },
      { role: 'tool', tool_name: 'get_weather', content: 'Error: down' },
    ]);
    expect(body['tools']).toEqual([
      {
        type: 'function',
        function: {
          name: 'get_weather',
          description: 'The weather of a city',
          parameters: { type: 'object', properties: {} },
        },
      },
    ]);
  });

  it('[3.1.4] none sends no tools, a named tool only that one; calls get ids', async () => {
    const llm = await opened('choice');
    const tools = [
      { name: 'get_weather', description: 'The weather' },
      { name: 'get_time', description: 'The time' },
    ];
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools, toolChoice: 'none' });
    expect(bodyOf(server.requests.at(-1))['tools']).toBeUndefined();
    expect(bodyOf(server.requests.at(-1))['options']).toBeUndefined();
    const response = await llm.chat({
      model: 'tools',
      messages: [{ role: 'user', content: 'Hi' }],
      tools,
      toolChoice: { name: 'get_weather' },
    });
    const body = bodyOf(server.requests.at(-1));
    expect((body['tools'] as { function: { name: string } }[]).map((t) => t.function.name)).toEqual(
      ['get_weather'],
    );
    expect((body['messages'] as { content: string }[])[0]?.content).toBe(
      'You must answer by calling the tool get_weather.',
    );
    expect(response.finish).toBe('tool-calls');
    expect(response.text).toBe('');
    expect(response.toolCalls).toEqual([
      {
        id: expect.stringMatching(/^call_\d+$/) as unknown,
        name: 'get_weather',
        input: { city: 'Paris' },
      },
      { id: 'call_x', name: 'get_weather', input: { city: 'Rome' } },
    ]);
  });

  it('[3.1.5] a stream gives the text pieces, then the answer', async () => {
    const llm = await opened('stream');
    const texts: string[] = [];
    let done: LlmChatResponse | undefined;
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Count' }] })) {
      if (chunk.type === 'text') {
        texts.push(chunk.text);
      } else if (chunk.type === 'done') {
        done = chunk.response;
      }
    }
    expect(bodyOf(server.requests.at(-1))['stream']).toBe(true);
    expect(texts).toEqual(['one ', 'two']);
    expect(done?.text).toBe('one two');
    expect(done?.finish).toBe('length');
    expect(done?.usage).toEqual({ inputTokens: 7, outputTokens: 4 });
  });

  it('[3.1.6] embeds the texts in one request', async () => {
    const llm = await opened('embed');
    const response = await llm.embed({ inputs: ['a', 'b'], dimensions: 2 });
    expect(server.requests.at(-1)).toMatchObject({
      path: '/api/embed',
      body: { model: 'minilm', input: ['a', 'b'], dimensions: 2 },
    });
    expect(response).toEqual({
      model: 'minilm',
      vectors: [
        [0, 1],
        [1, 1],
      ],
      inputTokens: 6,
    });
  });

  it('[3.1.7] a cancelled call closes its own request only', async () => {
    const llm = await opened('abort', 'slow');
    const before = server.requests.length;
    const controller = new AbortController();
    const cancelled = llm.chat({
      messages: [{ role: 'user', content: 'first' }],
      signal: controller.signal,
    });
    const other = llm.chat({ messages: [{ role: 'user', content: 'second' }] });
    await vi.waitFor(() => {
      expect(server.requests.length - before).toBe(2);
    });
    controller.abort();
    await expect(cancelled).rejects.toThrow(LlmCancelledError);
    await expect(other).resolves.toMatchObject({ text: '{"city":"Paris"}' });
    await vi.waitFor(() => {
      expect(closed).toEqual(['first']);
    });
  });

  it('[3.1.8] a cancelled stream closes its request; close aborts the streams', async () => {
    const llm = await opened('streams', 'slow');
    const before = server.requests.length;
    const controller = new AbortController();
    const iterator = llm.stream({
      messages: [{ role: 'user', content: 'streamed' }],
      signal: controller.signal,
    });
    const next = iterator.next();
    await vi.waitFor(() => {
      expect(server.requests.length - before).toBe(1);
    });
    controller.abort();
    await expect(next).rejects.toThrow(LlmCancelledError);
    await vi.waitFor(() => {
      expect(closed).toContain('streamed');
    });
    await llm.close();
    expect(llm.isConnected).toBe(false);
  });

  it('[3.1.9] reads LLM_OLLAMA_*; the API key joins the headers of .native()', async () => {
    vi.stubEnv('LLM_OLLAMA_BASE_URL', host);
    vi.stubEnv('LLM_OLLAMA_API_KEY', 'key-own');
    vi.stubEnv('LLM_OLLAMA_MODEL', 'qwen');
    const sent: Headers[] = [];
    const llm = LlmOllama.create()
      .configure(LLM_OLLAMA_CONFIG)
      .native({
        headers: { 'x-team': 'ai' },
        fetch: (input, init) => {
          sent.push(new Headers(init?.headers));
          return fetch(input, init);
        },
      })
      .attach();
    config.load({ sources: [envSource()] });
    expect(llm.$leyyo.options()).toMatchObject({ baseUrl: host, apiKey: 'key-own', model: 'qwen' });
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    expect(sent.at(-1)?.get('authorization')).toBe('Bearer key-own');
    expect(sent.at(-1)?.get('x-team')).toBe('ai');
    expect(server.requests.at(-1)?.url).toBe('/api/chat');
  });

  it('[3.1.10] reasoning is think; the thinking comes back as reasoning', async () => {
    const llm = await opened('thinking', 'thinker');
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'Hi' }],
      reasoning: { effort: 'high' },
      promptCache: true,
    });
    expect(bodyOf(server.requests.at(-1))['think']).toBe('high');
    expect(response.reasoning).toBe('Let me think');
    expect(response.text).toBe('Ok');
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: {} });
    expect(bodyOf(server.requests.at(-1))['think']).toBe(true);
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
      response: { reasoning: 'Hm', text: 'Ok' },
    });
    await expect(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: { budgetTokens: 2048 } }),
    ).rejects.toThrow(DeveloperError);
    await expect(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'image', url: 'https://example.com/a.png' }] },
        ],
      }),
    ).rejects.toThrow(DeveloperError);
  });

  it('[3.1.11] the library has no retries: maxRetries above 0 stops connect', async () => {
    const llm = LlmOllama.create('retries')
      .configure({ model: 'qwen', baseUrl: host, maxRetries: 2 })
      .attach();
    await expect(llm.connect()).rejects.toThrow(DeveloperError);
    const none = LlmOllama.create('no-retries')
      .configure({ model: 'qwen', baseUrl: host, maxRetries: 0 })
      .attach();
    await none.connect();
    expect(none.isConnected).toBe(true);
  });

  it('[3.1.12] audio is refused before a call', async () => {
    const llm = await opened('audio');
    expect(llm.audioTypes).toEqual([]);
    const count = server.requests.length;
    await expect(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' }] },
        ],
      }),
    ).rejects.toThrow(DeveloperError);
    expect(server.requests.length).toBe(count);
  });

  it('[3.1.13] tool arguments that are not an object fail the answer', async () => {
    const llm = await opened('bad-args');
    await expect(
      llm.chat({
        model: 'bad-tools',
        messages: [{ role: 'user', content: 'Hi' }],
        tools: [{ name: 'get_weather', description: 'The weather' }],
      }),
    ).rejects.toThrow(LlmOutputError);
  });

  it('[3.1.14] a stream cut before its done message fails; a stalling server times out and sees its requests closed', async () => {
    const ended: string[] = [];
    const piece = (content: string): string =>
      JSON.stringify({
        model: 'qwen',
        created_at: '2026-11-07T00:00:00Z',
        message: { role: 'assistant', content },
        done: false,
      }) + '\n';
    const stalling = await testKit.httpServer((request, response) => {
      const body = bodyOf(request);
      const kind =
        request.path === '/api/tags' ? 'tags' : body['stream'] === true ? 'stream' : 'chat';
      if (body['model'] === 'cut') {
        response.setHeader('content-type', 'application/x-ndjson');
        response.end(piece('Hel'));
        return undefined;
      }
      response.on('close', () => {
        ended.push(kind);
      });
      response.writeHead(200, {
        'content-type': kind === 'stream' ? 'application/x-ndjson' : 'application/json',
      });
      if (kind === 'stream') {
        response.write(piece('Hel'));
      } else {
        response.flushHeaders();
      }
      return undefined;
    });
    try {
      const llm = LlmOllama.create('stalling')
        .configure({
          model: 'qwen',
          baseUrl: stalling.url,
          timeoutMs: 300,
          streamIdleTimeoutMs: 300,
          pingTimeoutMs: 300,
        })
        .attach();
      await llm.connect();
      const ask = { messages: [{ role: 'user' as const, content: 'Hi' }] };
      const read = async (model?: string): Promise<unknown> =>
        testTool.rejectionOf(
          (async () => {
            for await (const chunk of llm.stream({
              ...ask,
              ...(model === undefined ? {} : { model }),
            })) {
              expect(chunk).toEqual({ type: 'text', text: 'Hel' });
            }
          })(),
        );
      const cut = await read('cut');
      // The library itself refuses a stream without its done message; never a finished answer.
      expect(cut).toBeInstanceOf(LlmProviderError);
      expect((cut as LlmProviderError).params).toMatchObject({ op: 'stream' });
      expect(await testTool.rejectionOf(llm.chat(ask))).toBeInstanceOf(LlmTimeoutError);
      expect(await testTool.rejectionOf(llm.ping())).toBeInstanceOf(LlmTimeoutError);
      expect(await read()).toBeInstanceOf(LlmTimeoutError);
      await vi.waitFor(() => {
        expect(ended).toEqual(expect.arrayContaining(['chat', 'tags', 'stream']));
      });
    } finally {
      await stalling.close();
    }
  });
});

describe('[3.2] sealed fields', () => {
  it('[3.2.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmOllamaConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    expect(sealed).toEqual(['apiKey', 'baseUrl']);
  });
});
