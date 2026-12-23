import type { ServerResponse } from 'node:http';
import { runInNewContext } from 'node:vm';
import { setFlagsFromString } from 'node:v8';
import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, DeveloperError, registry, Sealed } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmProviderError,
  LlmQuotaError,
  LlmOutputError,
  LlmRequestError,
  LlmTimeoutError,
  LlmUnavailableError,
  llms,
  type LlmChunk,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm-testing';
import { testMatch, testTool } from '@leyyo/core/testing';
import {
  testKit,
  type TestHttpRequest,
  type TestHttpHandler,
  type TestHttpServer,
} from '@leyyo/test';
import {
  ConnectionError,
  InvalidRequestError,
  RequestTimeoutError,
} from '@mistralai/mistralai/models/errors';
import { resetEnv } from '@mistralai/mistralai/lib/env';
import { LLM_MISTRAL_CONFIG, LlmMistral, LlmMistralConfig } from '@leyyo/llm-mistral';
import { mistral } from '@leyyo/llm-mistral/sdk';
import { vitestKit } from '@leyyo/test/vitest';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against Mistral when LLM_MISTRAL_API_KEY is set; skipped otherwise.
const env = testTool.envOf('LLM_MISTRAL');
const apiKey = env['apiKey'];
const model = env['model'] ?? 'mistral-small-latest';
const embeddingModel = env['embeddingModel'] ?? 'mistral-embed';

describe.skipIf(apiKey === undefined)('the shared suite on Mistral', () => {
  vitestKit.useRealRun({ package: '@leyyo/llm-mistral', target: 'Mistral API', kind: 'account' });
  llmSuite(2, {
    attach: (name) => LlmMistral.create(name).configure({ model, embeddingModel, apiKey }).attach(),
  });
});

/** Sends JSON with a status. */
const json = (response: ServerResponse, value: unknown, status = 200): void => {
  response.statusCode = status;
  response.setHeader('content-type', 'application/json');
  response.end(JSON.stringify(value));
};

/** A chat completion of the API with one choice. */
const completion = (message: Record<string, unknown>, finishReason: string): unknown => ({
  id: 'x',
  object: 'chat.completion',
  created: 0,
  model: 'mistral-small-2506',
  choices: [{ index: 0, message: { role: 'assistant', ...message }, finish_reason: finishReason }],
  usage: { prompt_tokens: 7, completion_tokens: 4, total_tokens: 11 },
});

describe('Mistral', () => {
  let handler: TestHttpHandler = (_request, response) => {
    json(response, completion({ content: 'Hello' }, 'stop'));
  };
  let server: TestHttpServer;
  let url = '';

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => handler(request, response));
    url = server.url;
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
  });

  /** An opened model on the fake server, or on another address. */
  const opened = async (name: string, baseUrl = url): Promise<LlmMistral> => {
    const llm = LlmMistral.create(name)
      .configure({
        model: 'mistral-small-latest',
        embeddingModel: 'mistral-embed',
        apiKey: 'none',
        baseUrl,
      })
      .native({ retryConfig: { strategy: 'none' } })
      .attach();
    await llm.connect();
    return llm;
  };

  test('[llm-t210] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = await opened('missing', 'http://127.0.0.1:1');
    assert.ok(llm.native instanceof mistral.Mistral);
    assert.equal(llm.tech, 'mistral');
    await assert.rejects(llm.ping(), LlmUnavailableError);
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hello' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t211] maps the errors by their status and class', async () => {
    const llm = await opened('errors');
    const statuses: [number, abstract new (...args: never[]) => object][] = [
      [401, LlmAuthenticationError],
      [403, LlmAuthenticationError],
      [429, LlmQuotaError],
      [400, LlmRequestError],
      [404, LlmRequestError],
      [422, LlmRequestError],
      [500, LlmUnavailableError],
      [503, LlmUnavailableError],
      [409, LlmProviderError],
    ];
    for (const [status, errorClass] of statuses) {
      handler = (_request, response) => {
        json(response, { message: 'no', detail: [] }, status);
      };
      await assert.rejects(llm.chat({ messages: [{ role: 'user', content: 'Hi' }] }), errorClass);
    }
    assert.ok(llm.mapError(new ConnectionError('x')) instanceof LlmUnavailableError);
    assert.ok(llm.mapError(new RequestTimeoutError('x')) instanceof LlmTimeoutError);
    assert.ok(llm.mapError(new InvalidRequestError('x')) instanceof LlmRequestError);
  });

  test('[llm-t212] ping lists the models', async () => {
    const llm = await opened('ping');
    handler = (_request, response) => {
      json(response, { object: 'list', data: [] });
    };
    await llm.ping();
    testMatch.like(server.requests.at(-1), { method: 'GET', path: '/v1/models' });
  });

  test('[llm-t213] maps the request: system, images, tool calls, tool results, options', async () => {
    const llm = await opened('request');
    handler = (_request, response) => {
      json(response, completion({ content: '{"city":"Paris"}' }, 'stop'));
    };
    const response = await llm.chat({
      system: 'Be exact.',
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
            { type: 'text', text: 'Let me check.' },
            { type: 'tool-call', id: 'abc123def', name: 'get_weather', input: { city: 'Paris' } },
          ],
        },
        {
          role: 'tool',
          content: [
            { type: 'tool-result', id: 'abc123def', name: 'get_weather', output: 'sunny' },
            {
              type: 'tool-result',
              id: 'abc123xyz',
              name: 'get_weather',
              output: 'down',
              isError: true,
            },
          ],
        },
      ],
      tools: [{ name: 'get_weather', description: 'The weather' }],
      toolChoice: 'required',
      maxTokens: 50,
      temperature: 0.2,
      topP: 0.9,
      stop: ['END'],
      output: {
        name: 'city',
        schema: { type: 'object', properties: { city: { type: 'string' } } },
      },
    });
    testMatch.same(response.output, { city: 'Paris' });
    testMatch.same(response.usage, { inputTokens: 7, outputTokens: 4 });
    assert.equal(response.model, 'mistral-small-2506');
    const body = bodyOf(server.requests.at(-1));
    assert.equal(server.requests.at(-1)?.url, '/v1/chat/completions');
    testMatch.like(body, {
      model: 'mistral-small-latest',
      max_tokens: 50,
      temperature: 0.2,
      top_p: 0.9,
      stop: ['END'],
      tool_choice: 'any',
      response_format: {
        type: 'json_schema',
        json_schema: {
          name: 'city',
          schema: { type: 'object', properties: { city: { type: 'string' } } },
          strict: true,
        },
      },
      tools: [
        {
          type: 'function',
          function: {
            name: 'get_weather',
            description: 'The weather',
            parameters: { type: 'object', properties: {} },
          },
        },
      ],
    });
    testMatch.like(body['messages'], [
      { role: 'system', content: 'Be exact.' },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Look' },
          { type: 'image_url', image_url: 'data:image/png;base64,AAAA' },
        ],
      },
      {
        role: 'assistant',
        content: 'Let me check.',
        tool_calls: [
          {
            id: 'abc123def',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
          },
        ],
      },
      { role: 'tool', tool_call_id: 'abc123def', name: 'get_weather', content: 'sunny' },
      { role: 'tool', tool_call_id: 'abc123xyz', name: 'get_weather', content: 'Error: down' },
    ]);
  });

  test('[llm-t214] the tool choice of a name, auto and none', async () => {
    const llm = await opened('choice');
    handler = (_request, response) => {
      json(response, completion({ content: 'ok' }, 'stop'));
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    const messages = [{ role: 'user' as const, content: 'Hi' }];
    await llm.chat({ messages, tools, toolChoice: { name: 'get_weather' } });
    testMatch.same(bodyOf(server.requests.at(-1))['tool_choice'], {
      type: 'function',
      function: { name: 'get_weather' },
    });
    await llm.chat({ messages, tools, toolChoice: 'none' });
    assert.equal(bodyOf(server.requests.at(-1))['tool_choice'], 'none');
    await llm.chat({ messages, tools });
    assert.equal(bodyOf(server.requests.at(-1))['tool_choice'], 'auto');
    await llm.chat({ messages });
    assert.equal(bodyOf(server.requests.at(-1))['tools'], undefined);
    assert.equal(bodyOf(server.requests.at(-1))['response_format'], undefined);
  });

  test('[llm-t215] maps the answer: tool calls with string, object or no arguments, text chunks, finishes', async () => {
    const llm = await opened('answer');
    handler = (_request, response) => {
      json(
        response,
        completion(
          {
            content: null,
            tool_calls: [
              { id: 'a1b2c3d4e', function: { name: 'get_weather', arguments: '{"city":"Paris"}' } },
              { function: { name: 'get_weather', arguments: { city: 'Rome' } } },
              { id: 'z9y8x7w6v', function: { name: 'get_weather', arguments: '' } },
            ],
          },
          'tool_calls',
        ),
      );
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    const response = await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools });
    assert.equal(response.finish, 'tool-calls');
    assert.equal(response.text, '');
    testMatch.same(
      response.toolCalls.map((c) => c.input),
      [{ city: 'Paris' }, { city: 'Rome' }, {}],
    );
    assert.equal(response.toolCalls[0]?.id, 'a1b2c3d4e');
    assert.match(response.toolCalls[1]?.id ?? '', /^[a-z0-9]{9}$/);

    const finishes: [string, string][] = [
      ['length', 'length'],
      ['model_length', 'length'],
      ['error', 'other'],
      ['stop', 'stop'],
    ];
    for (const [reason, finish] of finishes) {
      handler = (_request, res) => {
        json(
          res,
          completion(
            {
              content: [
                { type: 'thinking', thinking: [{ type: 'text', text: 'hmm' }] },
                { type: 'text', text: 'Hel' },
                { type: 'text', text: 'lo' },
              ],
            },
            reason,
          ),
        );
      };
      const answer = await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
      assert.equal(answer.finish, finish);
      assert.equal(answer.text, 'Hello');
    }
  });

  test('[llm-t216] streams text, tool calls and the usage', async () => {
    const llm = await opened('stream');
    handler = (request, response) => {
      assert.equal(bodyOf(request)['stream'], true);
      response.setHeader('content-type', 'text/event-stream');
      const chunk = (
        delta: Record<string, unknown>,
        finish: string | null,
        usage?: unknown,
      ): string =>
        `data: ${JSON.stringify({
          id: 'x',
          object: 'chat.completion.chunk',
          created: 0,
          model: 'mistral-small-2506',
          choices: [{ index: 0, delta, finish_reason: finish }],
          ...(usage === undefined ? {} : { usage }),
        })}\n\n`;
      response.write(chunk({ role: 'assistant', content: 'Hel' }, null));
      response.write(chunk({ content: 'lo' }, null));
      response.write(
        chunk(
          {
            content: '',
            tool_calls: [
              {
                id: 'a1b2c3d4e',
                index: 0,
                function: { name: 'get_weather', arguments: '{"city":' },
              },
              { index: 1, function: { name: 'get_weather', arguments: { city: 'Rome' } } },
            ],
          },
          null,
        ),
      );
      response.write(
        chunk({ tool_calls: [{ index: 0, function: { name: '', arguments: '"Paris"}' } }] }, null),
      );
      response.write(
        chunk({ content: '' }, 'tool_calls', {
          prompt_tokens: 9,
          completion_tokens: 5,
          total_tokens: 14,
        }),
      );
      response.end('data: [DONE]\n\n');
    };
    const chunks: LlmChunk[] = [];
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }], tools })) {
      chunks.push(chunk);
    }
    const texts = chunks.filter((c) => c.type === 'text').map((c) => c.text);
    testMatch.same(texts, ['Hel', 'lo']);
    const last = chunks.at(-1);
    assert.equal(last?.type, 'done');
    assert.equal(last.response.text, 'Hello');
    assert.equal(last.response.finish, 'tool-calls');
    testMatch.same(last.response.usage, { inputTokens: 9, outputTokens: 5 });
    assert.equal(last.response.model, 'mistral-small-2506');
    testMatch.same(
      last.response.toolCalls.map((c) => [c.id, c.input]),
      [
        ['a1b2c3d4e', { city: 'Paris' }],
        [testMatch.text(/^[a-z0-9]{9}$/), { city: 'Rome' }],
      ],
    );
  });

  test('[llm-t217] embeds texts in the order of the inputs', async () => {
    const llm = await opened('embed');
    handler = (_request, response) => {
      json(response, {
        id: 'x',
        object: 'list',
        model: 'mistral-embed',
        data: [
          { object: 'embedding', embedding: [0, 1], index: 1 },
          { object: 'embedding', embedding: [1, 0], index: 0 },
        ],
        usage: { prompt_tokens: 6, total_tokens: 6 },
      });
    };
    const response = await llm.embed({ inputs: ['a', 'b'], dimensions: 2 });
    testMatch.same(response.vectors, [
      [1, 0],
      [0, 1],
    ]);
    assert.equal(response.inputTokens, 6);
    testMatch.like(server.requests.at(-1), {
      path: '/v1/embeddings',
      body: { model: 'mistral-embed', input: ['a', 'b'], output_dimension: 2 },
    });
  });

  test('[llm-t218] reads LLM_MISTRAL_*, another name its own keys', () => {
    const main = LlmMistral.create().configure(LLM_MISTRAL_CONFIG).attach();
    const code = LlmMistral.create('code').configure(LLM_MISTRAL_CONFIG).attach();
    config.load({
      sources: [
        testTool.source({
          LLM_MISTRAL_API_KEY: 'key-main',
          LLM_MISTRAL_MODEL: 'mistral-large-latest',
          LLM_MISTRAL_CODE_API_KEY: 'key-code',
          LLM_MISTRAL_CODE_MODEL: 'codestral-latest',
        }),
      ],
    });
    testMatch.like(main.$leyyo.options(), {
      apiKey: 'key-main',
      model: 'mistral-large-latest',
    });
    testMatch.like(code.$leyyo.options(), { apiKey: 'key-code', model: 'codestral-latest' });
    assert.equal(code.model, 'codestral-latest');
  });

  test('[llm-t219] images by URL, PDFs as document chunks, the effort and the thinking', async () => {
    const llm = await opened('documents');
    handler = (_request, response) => {
      json(
        response,
        completion(
          {
            content: [
              { type: 'thinking', thinking: [{ type: 'text', text: 'Weigh it' }] },
              { type: 'text', text: 'Done' },
            ],
          },
          'stop',
        ),
      );
    };
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'image', url: 'https://example.com/a.png' },
            { type: 'file', mediaType: 'application/pdf', data: 'JVBE', name: 'a.pdf' },
            { type: 'file', mediaType: 'application/pdf', url: 'https://example.com/b.pdf' },
          ],
        },
      ],
      reasoning: { effort: 'high' },
    });
    assert.equal(response.reasoning, 'Weigh it');
    assert.equal(response.text, 'Done');
    const body = bodyOf(server.requests.at(-1));
    testMatch.same(body['messages'], [
      {
        role: 'user',
        content: [
          { type: 'image_url', image_url: 'https://example.com/a.png' },
          {
            type: 'document_url',
            document_url: 'data:application/pdf;base64,JVBE',
            document_name: 'a.pdf',
          },
          { type: 'document_url', document_url: 'https://example.com/b.pdf' },
        ],
      },
    ]);
    assert.equal(body['reasoning_effort'], 'high');
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }], promptCache: true }),
      DeveloperError,
    );
  });

  test('[llm-t308] without an API key the client gets an empty one, never MISTRAL_API_KEY', async () => {
    vi.stubEnv('MISTRAL_API_KEY', 'key-env');
    // The SDK keeps the variables it read; it reads them again here.
    resetEnv();
    try {
      const keyless = LlmMistral.create('keyless')
        .configure({ model: 'mistral-small-latest', baseUrl: url })
        .native({ retryConfig: { strategy: 'none' } })
        .attach();
      await keyless.connect();
      handler = (_request, response) => {
        json(response, completion({ content: 'Hello' }, 'stop'));
      };
      await keyless.chat({ messages: [{ role: 'user', content: 'Hi' }] });
      const sent = server.requests.at(-1)?.headers.authorization;
      assert.ok(!String(sent).includes('key-env'));
    } finally {
      vi.unstubAllEnvs();
      resetEnv();
    }
  });

  test('[llm-t220] maxRetries 0 turns the retries off, more retries a failed call', async () => {
    const retrying = LlmMistral.create('retrying')
      .configure({ model: 'mistral-small-latest', apiKey: 'none', baseUrl: url, maxRetries: 2 })
      .attach();
    await retrying.connect();
    let failures = 1;
    handler = (_request, response) => {
      if (failures-- > 0) {
        json(response, { message: 'busy' }, 503);
      } else {
        json(response, completion({ content: 'Back' }, 'stop'));
      }
    };
    const count = server.requests.length;
    assert.equal(
      (await retrying.chat({ messages: [{ role: 'user', content: 'Hi' }] })).text,
      'Back',
    );
    assert.equal(server.requests.length - count, 2);
    const once = LlmMistral.create('once')
      .configure({ model: 'mistral-small-latest', apiKey: 'none', baseUrl: url, maxRetries: 0 })
      .native({ retryConfig: { strategy: 'backoff' } })
      .attach();
    await once.connect();
    failures = 1;
    await assert.rejects(
      once.chat({ messages: [{ role: 'user', content: 'Hi' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t221] recordings as input_audio chunks, inline only', async () => {
    const llm = await opened('audio');
    handler = (_request, response) => {
      json(response, completion({ content: 'Heard' }, 'stop'));
    };
    assert.equal(llm.hasAudioUrls, false);
    const response = await llm.chat({
      model: 'voxtral-mini-latest',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Transcribe' },
            { type: 'audio', mediaType: 'audio/mpeg', data: 'SUQz' },
          ],
        },
      ],
    });
    assert.equal(response.text, 'Heard');
    testMatch.same(bodyOf(server.requests.at(-1))['messages'], [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'Transcribe' },
          { type: 'input_audio', input_audio: 'SUQz' },
        ],
      },
    ]);
    const count = server.requests.length;
    for (const part of [
      { type: 'audio', mediaType: 'audio/mpeg', url: 'https://example.com/a.mp3' },
      { type: 'audio', mediaType: 'audio/aac', data: 'AAAA' },
    ] as const) {
      await assert.rejects(
        llm.chat({ messages: [{ role: 'user', content: [part] }] }),
        DeveloperError,
      );
    }
    assert.equal(server.requests.length, count);
  });

  test('[llm-t222] tool arguments that are not a JSON object fail the answer', async () => {
    const llm = await opened('bad-args');
    handler = (_request, response) => {
      json(
        response,
        completion(
          {
            content: null,
            tool_calls: [
              { id: 'z9y8x7w6v', function: { name: 'get_weather', arguments: '{"city":"Par' } },
            ],
          },
          'length',
        ),
      );
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools }),
      LlmOutputError,
    );
  });

  /** A server-sent chunk of a stream with one choice. */
  const sseChunk = (delta: Record<string, unknown>, finish: string | null = null): string =>
    `data: ${JSON.stringify({
      id: 'x',
      object: 'chat.completion.chunk',
      created: 0,
      model: 'mistral-small-2506',
      choices: [{ index: 0, delta, finish_reason: finish }],
    })}\n\n`;
  const ASK = { messages: [{ role: 'user' as const, content: 'Hi' }] };

  /** Every chunk of a stream. */
  const chunksOf = async (stream: AsyncIterable<LlmChunk>): Promise<LlmChunk[]> => {
    const chunks: LlmChunk[] = [];
    for await (const chunk of stream) {
      chunks.push(chunk);
    }
    return chunks;
  };

  test('[llm-t223] streamed tool calls without an index stay apart: by their id, or by their name', async () => {
    const llm = await opened('no-index');
    let pieces: string[] = [];
    handler = (_request, response) => {
      response.setHeader('content-type', 'text/event-stream');
      response.end(pieces.join('') + 'data: [DONE]\n\n');
    };
    // Two calls, one per chunk, without an index (the SDK fills in 0 for both).
    pieces = [
      sseChunk({
        tool_calls: [{ id: 'aaaaaaaa1', function: { name: 'a', arguments: '{"a":1}' } }],
      }),
      sseChunk({
        tool_calls: [{ id: 'bbbbbbbb2', function: { name: 'b', arguments: '{"b":2}' } }],
      }),
      sseChunk({ content: '' }, 'tool_calls'),
    ];
    testMatch.like((await chunksOf(llm.stream(ASK))).at(-1), {
      response: {
        toolCalls: [
          { id: 'aaaaaaaa1', name: 'a', input: { a: 1 } },
          { id: 'bbbbbbbb2', name: 'b', input: { b: 2 } },
        ],
      },
    });
    // Without ids too: a second name starts a second call.
    pieces = [
      sseChunk({ tool_calls: [{ function: { name: 'a', arguments: '{"a":1}' } }] }),
      sseChunk({ tool_calls: [{ function: { name: 'b', arguments: '{"b":2}' } }] }),
      sseChunk({ content: '' }, 'tool_calls'),
    ];
    const done = (await chunksOf(llm.stream(ASK))).at(-1);
    testMatch.like(done, {
      response: {
        toolCalls: [
          { name: 'a', input: { a: 1 } },
          { name: 'b', input: { b: 2 } },
        ],
      },
    });
    // One call in pieces, its id and name sent again: still one call.
    pieces = [
      sseChunk({ tool_calls: [{ id: 'ccccccccc', function: { name: 'f', arguments: '{"q":' } }] }),
      sseChunk({ tool_calls: [{ id: 'ccccccccc', function: { name: 'f', arguments: '"x"}' } }] }),
      sseChunk({ content: '' }, 'tool_calls'),
    ];
    testMatch.like((await chunksOf(llm.stream(ASK))).at(-1), {
      response: { toolCalls: [{ id: 'ccccccccc', name: 'f', input: { q: 'x' } }] },
    });
  });

  test('[llm-t224] a stream that ends without a finish reason is cut, never a finished answer', async () => {
    const llm = await opened('cut');
    handler = (_request, response) => {
      response.setHeader('content-type', 'text/event-stream');
      response.end(sseChunk({ role: 'assistant', content: 'Hel' }));
    };
    const cut = await testTool.rejectionOf(chunksOf(llm.stream(ASK)));
    assert.ok(cut instanceof LlmProviderError);
    testMatch.like(cut.params, { op: 'stream', reason: 'truncated' });
  });

  test('[llm-t225] a server that stalls after its headers times out; a stream the caller leaves ends its request', async () => {
    const closed: string[] = [];
    handler = (request, response) => {
      const isStream = bodyOf(request)['stream'] === true;
      response.on('close', () => {
        closed.push(isStream ? 'stream' : request.path);
      });
      response.writeHead(200, {
        'content-type': isStream ? 'text/event-stream' : 'application/json',
      });
      if (isStream) {
        response.write(sseChunk({ role: 'assistant', content: 'Hel' }));
      } else {
        response.flushHeaders();
      }
    };
    const llm = LlmMistral.create('stalling')
      .configure({
        model: 'mistral-small-latest',
        apiKey: 'none',
        baseUrl: url,
        maxRetries: 0,
        timeoutMs: 300,
        streamIdleTimeoutMs: 300,
        pingTimeoutMs: 300,
      })
      .attach();
    await llm.connect();
    assert.ok((await testTool.rejectionOf(llm.chat(ASK))) instanceof LlmTimeoutError);
    assert.ok((await testTool.rejectionOf(llm.ping())) instanceof LlmTimeoutError);
    const stream = await testTool.rejectionOf(chunksOf(llm.stream(ASK)));
    testMatch.like((stream as LlmTimeoutError).params, { op: 'stream', timeoutMs: 300 });
    // Closes are seen late on a loaded machine: wait longer than the default second, inside a
    // test limit above Vitest's 5 s default.
    await vi.waitFor(
      () => {
        testMatch.same(closed, testMatch.someOf(['/v1/chat/completions', '/v1/models', 'stream']));
      },
      { timeout: 10_000 },
    );
    closed.length = 0;
    for await (const chunk of llm.stream(ASK)) {
      testMatch.same(chunk, { type: 'text', text: 'Hel' });
      break;
    }
    await vi.waitFor(
      () => {
        testMatch.same(closed, ['stream']);
      },
      { timeout: 10_000 },
    );
  }, 15_000);

  test('[llm-t311] a request that timed out ends on the server also after a garbage collection (llm-287)', async () => {
    // The SDK sends a clone of its request; Node's fetch links a clone's signal weakly, so without
    // the driver's fetcher an abort is lost after a collection and the request stays open.
    setFlagsFromString('--expose-gc');
    const gc = runInNewContext('gc') as () => void;
    let isClosed = false;
    let isIn = false;
    handler = (_request, response) => {
      isIn = true;
      response.on('close', () => {
        isClosed = true;
      });
      response.writeHead(200, { 'content-type': 'application/json' });
      response.flushHeaders();
    };
    const llm = LlmMistral.create('collected')
      .configure({
        model: 'mistral-small-latest',
        apiKey: 'none',
        baseUrl: url,
        maxRetries: 0,
        timeoutMs: 1_000,
      })
      .attach();
    await llm.connect();
    const chat = testTool.rejectionOf(llm.chat(ASK));
    await vi.waitFor(() => {
      assert.ok(isIn);
    });
    gc();
    await new Promise((resolve) => setImmediate(resolve));
    gc();
    assert.ok((await chat) instanceof LlmTimeoutError);
    await vi.waitFor(() => {
      assert.ok(isClosed);
    });
  });
});

describe('sealed fields', () => {
  test('[llm-t226] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmMistralConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl']);
  });
});
