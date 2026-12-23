import type { ServerResponse } from 'node:http';
import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, DeveloperError, registry, Sealed } from '@leyyo/core';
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
import { llmSuite } from '@leyyo/llm-testing';
import { testMatch, testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import { LLM_OLLAMA_CONFIG, LlmOllama, LlmOllamaConfig } from '@leyyo/llm-ollama';
import { ollama } from '@leyyo/llm-ollama/sdk';
import { vitestKit } from '@leyyo/test/vitest';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against a server when LLM_OLLAMA_BASE_URL is set (`http://localhost:41434` of ly-ollama);
// skipped otherwise.
const env = testTool.envOf('LLM_OLLAMA');
const url = env['baseUrl'];
const model = env['model'] ?? 'qwen2.5:1.5b';
const embeddingModel = env['embeddingModel'] ?? 'all-minilm';

/**
 * The limit of a test against a model on a CPU (llm-369, `docs/design.md`): a request of the
 * catalog's `qwen2.5:1.5b` takes about 30 s on a calm machine and was seen at 100 s next to other
 * work, and a tool round trip is two requests.
 */
const CPU_MODEL_TIMEOUT_MS = 300_000;

describe.skipIf(url === undefined)('the shared suite on Ollama', () => {
  vitestKit.useRealRun({
    package: '@leyyo/llm-ollama',
    target: 'Ollama (ollama/ollama:latest)',
    kind: 'container',
  });
  llmSuite(2, {
    attach: (name) =>
      LlmOllama.create(name).configure({ model, embeddingModel, baseUrl: url }).attach(),
    // One model slot on a CPU: the OpenAI suite at /v1 of the same server takes turns with this one.
    ...(url !== undefined && URL.canParse(url) ? { exclusive: new URL(url).host } : {}),
    timeoutMs: CPU_MODEL_TIMEOUT_MS,
  });
});

describe('Ollama', () => {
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

  test('[llm-t227] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = LlmOllama.create('down')
      .configure({ model: 'qwen', baseUrl: 'http://127.0.0.1:1' })
      .attach();
    await llm.connect();
    assert.ok(llm.native instanceof ollama.Ollama);
    assert.equal(llm.tech, 'ollama');
    await assert.rejects(llm.ping(), LlmUnavailableError);
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t228] maps the response errors by their status, and network errors', async () => {
    const llm = await opened('errors');
    const of = (status: number): unknown =>
      llm.mapError(Object.assign(new Error('x'), { name: 'ResponseError', status_code: status }));
    assert.ok(of(401) instanceof LlmAuthenticationError);
    assert.ok(of(403) instanceof LlmAuthenticationError);
    assert.ok(of(429) instanceof LlmQuotaError);
    assert.ok(of(400) instanceof LlmRequestError);
    assert.ok(of(404) instanceof LlmRequestError);
    // A slow call is a timeout of that call (504), never an unavailable server.
    assert.ok(of(408) instanceof LlmTimeoutError);
    assert.ok(of(504) instanceof LlmTimeoutError);
    assert.ok(of(503) instanceof LlmUnavailableError);
    assert.ok(of(418) instanceof LlmProviderError);
    const refused = Object.assign(new Error('x'), { code: 'ECONNREFUSED' });
    assert.ok(llm.mapError(new TypeError('fetch failed')) instanceof LlmUnavailableError);
    assert.ok(llm.mapError(new Error('x', { cause: refused })) instanceof LlmUnavailableError);
    assert.ok(llm.mapError(new Error('other')) instanceof LlmProviderError);
    assert.ok(llm.mapError('text') instanceof LlmProviderError);
    await assert.rejects(
      llm.chat({ model: 'missing', messages: [{ role: 'user', content: 'Hi' }] }),
      LlmRequestError,
    );
    await assert.rejects(
      llm.chat({ model: 'broken', messages: [{ role: 'user', content: 'Hi' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t229] sends the messages, options, schema and forced tools; reads the answer', async () => {
    const llm = await opened('request');
    await llm.ping();
    assert.equal(server.requests.at(-1)?.url, '/api/tags');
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
    testMatch.same(response.output, { city: 'Paris' });
    assert.equal(response.finish, 'stop');
    testMatch.same(response.usage, { inputTokens: 7, outputTokens: 4 });
    const body = bodyOf(server.requests.at(-1));
    assert.equal(server.requests.at(-1)?.url, '/api/chat');
    testMatch.like(body, {
      model: 'qwen',
      stream: false,
      format: { type: 'object', properties: { city: { type: 'string' } } },
      options: { num_predict: 20, temperature: 0.5, top_p: 0.9, stop: ['END'] },
    });
    testMatch.same(body['messages'], [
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
    testMatch.same(body['tools'], [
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

  test('[llm-t230] none sends no tools, a named tool only that one; calls get ids', async () => {
    const llm = await opened('choice');
    const tools = [
      { name: 'get_weather', description: 'The weather' },
      { name: 'get_time', description: 'The time' },
    ];
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools, toolChoice: 'none' });
    assert.equal(bodyOf(server.requests.at(-1))['tools'], undefined);
    assert.equal(bodyOf(server.requests.at(-1))['options'], undefined);
    const response = await llm.chat({
      model: 'tools',
      messages: [{ role: 'user', content: 'Hi' }],
      tools,
      toolChoice: { name: 'get_weather' },
    });
    const body = bodyOf(server.requests.at(-1));
    testMatch.same(
      (body['tools'] as { function: { name: string } }[]).map((t) => t.function.name),
      ['get_weather'],
    );
    assert.equal(
      (body['messages'] as { content: string }[])[0]?.content,
      'You must answer by calling the tool get_weather.',
    );
    assert.equal(response.finish, 'tool-calls');
    assert.equal(response.text, '');
    testMatch.same(response.toolCalls, [
      {
        id: testMatch.text(/^call_\d+$/),
        name: 'get_weather',
        input: { city: 'Paris' },
      },
      { id: 'call_x', name: 'get_weather', input: { city: 'Rome' } },
    ]);
  });

  test('[llm-t231] a stream gives the text pieces, then the answer', async () => {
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
    assert.equal(bodyOf(server.requests.at(-1))['stream'], true);
    testMatch.same(texts, ['one ', 'two']);
    assert.equal(done?.text, 'one two');
    assert.equal(done.finish, 'length');
    testMatch.same(done.usage, { inputTokens: 7, outputTokens: 4 });
  });

  test('[llm-t232] embeds the texts in one request', async () => {
    const llm = await opened('embed');
    const response = await llm.embed({ inputs: ['a', 'b'], dimensions: 2 });
    testMatch.like(server.requests.at(-1), {
      path: '/api/embed',
      body: { model: 'minilm', input: ['a', 'b'], dimensions: 2 },
    });
    testMatch.same(response, {
      model: 'minilm',
      vectors: [
        [0, 1],
        [1, 1],
      ],
      inputTokens: 6,
    });
  });

  test('[llm-t233] a cancelled call closes its own request only', async () => {
    const llm = await opened('abort', 'slow');
    const before = server.requests.length;
    const controller = new AbortController();
    const cancelled = llm.chat({
      messages: [{ role: 'user', content: 'first' }],
      signal: controller.signal,
    });
    const other = llm.chat({ messages: [{ role: 'user', content: 'second' }] });
    await vi.waitFor(() => {
      assert.equal(server.requests.length - before, 2);
    });
    controller.abort();
    await assert.rejects(cancelled, LlmCancelledError);
    testMatch.like(await other, { text: '{"city":"Paris"}' });
    await vi.waitFor(() => {
      testMatch.same(closed, ['first']);
    });
  });

  test('[llm-t234] a cancelled stream closes its request; close aborts the streams', async () => {
    const llm = await opened('streams', 'slow');
    const before = server.requests.length;
    const controller = new AbortController();
    const iterator = llm.stream({
      messages: [{ role: 'user', content: 'streamed' }],
      signal: controller.signal,
    });
    const next = iterator.next();
    await vi.waitFor(() => {
      assert.equal(server.requests.length - before, 1);
    });
    controller.abort();
    await assert.rejects(next, LlmCancelledError);
    await vi.waitFor(() => {
      assert.ok(closed.includes('streamed'));
    });
    await llm.close();
    assert.equal(llm.isConnected, false);
  });

  test('[llm-t235] reads LLM_OLLAMA_*; the API key joins the headers of .native()', async () => {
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
    config.load({
      sources: [
        testTool.source({
          LLM_OLLAMA_BASE_URL: host,
          LLM_OLLAMA_API_KEY: 'key-own',
          LLM_OLLAMA_MODEL: 'qwen',
        }),
      ],
    });
    testMatch.like(llm.$leyyo.options(), { baseUrl: host, apiKey: 'key-own', model: 'qwen' });
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    assert.equal(sent.at(-1)?.get('authorization'), 'Bearer key-own');
    assert.equal(sent.at(-1)?.get('x-team'), 'ai');
    assert.equal(server.requests.at(-1)?.url, '/api/chat');
  });

  test('[llm-t309] the library never sends OLLAMA_API_KEY to ollama.com, with an apiKey or without one', async () => {
    vi.stubEnv('OLLAMA_API_KEY', 'key-env');
    const sent: Headers[] = [];
    // Ollama's cloud, answered by the fake server.
    const cloud = (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
      sent.push(new Headers(init?.headers));
      const address = new URL(input instanceof Request ? input.url : input);
      return fetch(`${host}${address.pathname}`, init);
    };
    const own = LlmOllama.create('own')
      .configure({ model: 'qwen', baseUrl: 'https://ollama.com', apiKey: 'key-own' })
      .native({ fetch: cloud })
      .attach();
    await own.connect();
    await own.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    assert.equal(sent.at(-1)?.get('authorization'), 'Bearer key-own');
    const keyless = LlmOllama.create('keyless')
      .configure({ model: 'qwen', baseUrl: 'https://ollama.com' })
      .native({ fetch: cloud })
      .attach();
    await keyless.connect();
    await keyless.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    assert.equal(sent.at(-1)?.get('authorization'), null);
  });

  test('[llm-t236] reasoning is think; the thinking comes back as reasoning', async () => {
    const llm = await opened('thinking', 'thinker');
    const response = await llm.chat({
      messages: [{ role: 'user', content: 'Hi' }],
      reasoning: { effort: 'high' },
      promptCache: true,
    });
    assert.equal(bodyOf(server.requests.at(-1))['think'], 'high');
    assert.equal(response.reasoning, 'Let me think');
    assert.equal(response.text, 'Ok');
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: {} });
    assert.equal(bodyOf(server.requests.at(-1))['think'], true);
    const chunks: LlmChunk[] = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    testMatch.same(chunks.slice(0, 2), [
      { type: 'reasoning', text: 'Hm' },
      { type: 'text', text: 'Ok' },
    ]);
    testMatch.like(chunks.at(-1), {
      type: 'done',
      response: { reasoning: 'Hm', text: 'Ok' },
    });
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: { budgetTokens: 2048 } }),
      DeveloperError,
    );
    await assert.rejects(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'image', url: 'https://example.com/a.png' }] },
        ],
      }),
      DeveloperError,
    );
  });

  test('[llm-t237] the library has no retries: maxRetries above 0 stops connect', async () => {
    const llm = LlmOllama.create('retries')
      .configure({ model: 'qwen', baseUrl: host, maxRetries: 2 })
      .attach();
    await assert.rejects(llm.connect(), DeveloperError);
    const none = LlmOllama.create('no-retries')
      .configure({ model: 'qwen', baseUrl: host, maxRetries: 0 })
      .attach();
    await none.connect();
    assert.equal(none.isConnected, true);
  });

  test('[llm-t238] audio is refused before a call', async () => {
    const llm = await opened('audio');
    testMatch.same(llm.audioTypes, []);
    const count = server.requests.length;
    await assert.rejects(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' }] },
        ],
      }),
      DeveloperError,
    );
    assert.equal(server.requests.length, count);
  });

  test('[llm-t239] tool arguments that are not an object fail the answer', async () => {
    const llm = await opened('bad-args');
    await assert.rejects(
      llm.chat({
        model: 'bad-tools',
        messages: [{ role: 'user', content: 'Hi' }],
        tools: [{ name: 'get_weather', description: 'The weather' }],
      }),
      LlmOutputError,
    );
  });

  test('[llm-t240] a stream cut before its done message fails; a stalling server times out and sees its requests closed', async () => {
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
              testMatch.same(chunk, { type: 'text', text: 'Hel' });
            }
          })(),
        );
      const cut = await read('cut');
      // The library itself refuses a stream without its done message; never a finished answer.
      assert.ok(cut instanceof LlmProviderError);
      testMatch.like(cut.params, { op: 'stream' });
      assert.ok((await testTool.rejectionOf(llm.chat(ask))) instanceof LlmTimeoutError);
      assert.ok((await testTool.rejectionOf(llm.ping())) instanceof LlmTimeoutError);
      assert.ok((await read()) instanceof LlmTimeoutError);
      await vi.waitFor(() => {
        testMatch.same(ended, testMatch.someOf(['chat', 'tags', 'stream']));
      });
    } finally {
      await stalling.close();
    }
  });
});

describe('sealed fields', () => {
  test('[llm-t241] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmOllamaConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl']);
  });
});
