import type { ServerResponse } from 'node:http';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, DeveloperError, envSource, registry, Sealed } from '@leyyo/core';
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
import { llmSuite } from '@leyyo/llm/testing';
import { testTool } from '@leyyo/core/testing';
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
import { LLM_MISTRAL_CONFIG, LlmMistral, LlmMistralConfig, mistral } from '@leyyo/llm-mistral';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against Mistral when LLM_MISTRAL_API_KEY is set; skipped otherwise.
const env = testTool.envOf('LLM_MISTRAL');
const apiKey = env['apiKey'];
const model = env['model'] ?? 'mistral-small-latest';
const embeddingModel = env['embeddingModel'] ?? 'mistral-embed';

describe.skipIf(apiKey === undefined)('[2] the shared suite on Mistral', () => {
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

describe('[3.1] Mistral', () => {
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

  it('[3.1.1] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = await opened('missing', 'http://127.0.0.1:1');
    expect(llm.native).toBeInstanceOf(mistral.Mistral);
    expect(llm.tech).toBe('mistral');
    await expect(llm.ping()).rejects.toThrow(LlmUnavailableError);
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hello' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });

  it('[3.1.2] maps the errors by their status and class', async () => {
    const llm = await opened('errors');
    const statuses: [number, unknown][] = [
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
      await expect(llm.chat({ messages: [{ role: 'user', content: 'Hi' }] })).rejects.toThrow(
        errorClass,
      );
    }
    expect(llm.mapError(new ConnectionError('x'))).toBeInstanceOf(LlmUnavailableError);
    expect(llm.mapError(new RequestTimeoutError('x'))).toBeInstanceOf(LlmTimeoutError);
    expect(llm.mapError(new InvalidRequestError('x'))).toBeInstanceOf(LlmRequestError);
  });

  it('[3.1.3] ping lists the models', async () => {
    const llm = await opened('ping');
    handler = (_request, response) => {
      json(response, { object: 'list', data: [] });
    };
    await llm.ping();
    expect(server.requests.at(-1)).toMatchObject({ method: 'GET', path: '/v1/models' });
  });

  it('[3.1.4] maps the request: system, images, tool calls, tool results, options', async () => {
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
    expect(response.output).toEqual({ city: 'Paris' });
    expect(response.usage).toEqual({ inputTokens: 7, outputTokens: 4 });
    expect(response.model).toBe('mistral-small-2506');
    const body = bodyOf(server.requests.at(-1));
    expect(server.requests.at(-1)?.url).toBe('/v1/chat/completions');
    expect(body).toMatchObject({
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
    expect(body['messages']).toMatchObject([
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

  it('[3.1.5] the tool choice of a name, auto and none', async () => {
    const llm = await opened('choice');
    handler = (_request, response) => {
      json(response, completion({ content: 'ok' }, 'stop'));
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    const messages = [{ role: 'user' as const, content: 'Hi' }];
    await llm.chat({ messages, tools, toolChoice: { name: 'get_weather' } });
    expect(bodyOf(server.requests.at(-1))['tool_choice']).toEqual({
      type: 'function',
      function: { name: 'get_weather' },
    });
    await llm.chat({ messages, tools, toolChoice: 'none' });
    expect(bodyOf(server.requests.at(-1))['tool_choice']).toBe('none');
    await llm.chat({ messages, tools });
    expect(bodyOf(server.requests.at(-1))['tool_choice']).toBe('auto');
    await llm.chat({ messages });
    expect(bodyOf(server.requests.at(-1))['tools']).toBeUndefined();
    expect(bodyOf(server.requests.at(-1))['response_format']).toBeUndefined();
  });

  it('[3.1.6] maps the answer: tool calls with string, object or no arguments, text chunks, finishes', async () => {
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
    expect(response.finish).toBe('tool-calls');
    expect(response.text).toBe('');
    expect(response.toolCalls.map((c) => c.input)).toEqual([
      { city: 'Paris' },
      { city: 'Rome' },
      {},
    ]);
    expect(response.toolCalls[0]?.id).toBe('a1b2c3d4e');
    expect(response.toolCalls[1]?.id).toMatch(/^[a-z0-9]{9}$/);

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
      expect(answer.finish).toBe(finish);
      expect(answer.text).toBe('Hello');
    }
  });

  it('[3.1.7] streams text, tool calls and the usage', async () => {
    const llm = await opened('stream');
    handler = (request, response) => {
      expect(bodyOf(request)['stream']).toBe(true);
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
    expect(texts).toEqual(['Hel', 'lo']);
    const last = chunks.at(-1);
    expect(last?.type).toBe('done');
    if (last?.type !== 'done') {
      return;
    }
    expect(last.response.text).toBe('Hello');
    expect(last.response.finish).toBe('tool-calls');
    expect(last.response.usage).toEqual({ inputTokens: 9, outputTokens: 5 });
    expect(last.response.model).toBe('mistral-small-2506');
    expect(last.response.toolCalls.map((c) => [c.id, c.input])).toEqual([
      ['a1b2c3d4e', { city: 'Paris' }],
      [expect.stringMatching(/^[a-z0-9]{9}$/), { city: 'Rome' }],
    ]);
  });

  it('[3.1.8] embeds texts in the order of the inputs', async () => {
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
    expect(response.vectors).toEqual([
      [1, 0],
      [0, 1],
    ]);
    expect(response.inputTokens).toBe(6);
    expect(server.requests.at(-1)).toMatchObject({
      path: '/v1/embeddings',
      body: { model: 'mistral-embed', input: ['a', 'b'], output_dimension: 2 },
    });
  });

  it('[3.1.9] reads LLM_MISTRAL_*, another name its own keys', () => {
    vi.stubEnv('LLM_MISTRAL_API_KEY', 'key-main');
    vi.stubEnv('LLM_MISTRAL_MODEL', 'mistral-large-latest');
    vi.stubEnv('LLM_MISTRAL_CODE_API_KEY', 'key-code');
    vi.stubEnv('LLM_MISTRAL_CODE_MODEL', 'codestral-latest');
    const main = LlmMistral.create().configure(LLM_MISTRAL_CONFIG).attach();
    const code = LlmMistral.create('code').configure(LLM_MISTRAL_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(main.$leyyo.options()).toMatchObject({
      apiKey: 'key-main',
      model: 'mistral-large-latest',
    });
    expect(code.$leyyo.options()).toMatchObject({ apiKey: 'key-code', model: 'codestral-latest' });
    expect(code.model).toBe('codestral-latest');
  });

  it('[3.1.10] images by URL, PDFs as document chunks, the effort and the thinking', async () => {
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
    expect(response.reasoning).toBe('Weigh it');
    expect(response.text).toBe('Done');
    const body = bodyOf(server.requests.at(-1));
    expect(body['messages']).toEqual([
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
    expect(body['reasoning_effort']).toBe('high');
    await expect(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }], promptCache: true }),
    ).rejects.toThrow(DeveloperError);
  });

  it('[3.1.11] maxRetries 0 turns the retries off, more retries a failed call', async () => {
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
    expect((await retrying.chat({ messages: [{ role: 'user', content: 'Hi' }] })).text).toBe(
      'Back',
    );
    expect(server.requests.length - count).toBe(2);
    const once = LlmMistral.create('once')
      .configure({ model: 'mistral-small-latest', apiKey: 'none', baseUrl: url, maxRetries: 0 })
      .native({ retryConfig: { strategy: 'backoff' } })
      .attach();
    await once.connect();
    failures = 1;
    await expect(once.chat({ messages: [{ role: 'user', content: 'Hi' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });

  it('[3.1.12] recordings as input_audio chunks, inline only', async () => {
    const llm = await opened('audio');
    handler = (_request, response) => {
      json(response, completion({ content: 'Heard' }, 'stop'));
    };
    expect(llm.hasAudioUrls).toBe(false);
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
    expect(response.text).toBe('Heard');
    expect(bodyOf(server.requests.at(-1))['messages']).toEqual([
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
      await expect(llm.chat({ messages: [{ role: 'user', content: [part] }] })).rejects.toThrow(
        DeveloperError,
      );
    }
    expect(server.requests.length).toBe(count);
  });

  it('[3.1.13] tool arguments that are not a JSON object fail the answer', async () => {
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
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools })).rejects.toThrow(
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

  it('[3.1.14] streamed tool calls without an index stay apart: by their id, or by their name', async () => {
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
    expect((await chunksOf(llm.stream(ASK))).at(-1)).toMatchObject({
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
    expect(done).toMatchObject({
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
    expect((await chunksOf(llm.stream(ASK))).at(-1)).toMatchObject({
      response: { toolCalls: [{ id: 'ccccccccc', name: 'f', input: { q: 'x' } }] },
    });
  });

  it('[3.1.15] a stream that ends without a finish reason is cut, never a finished answer', async () => {
    const llm = await opened('cut');
    handler = (_request, response) => {
      response.setHeader('content-type', 'text/event-stream');
      response.end(sseChunk({ role: 'assistant', content: 'Hel' }));
    };
    const cut = await testTool.rejectionOf(chunksOf(llm.stream(ASK)));
    expect(cut).toBeInstanceOf(LlmProviderError);
    expect((cut as LlmProviderError).params).toMatchObject({ op: 'stream', reason: 'truncated' });
  });

  it('[3.1.16] a server that stalls after its headers times out; a stream the caller leaves ends its request', async () => {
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
    expect(await testTool.rejectionOf(llm.chat(ASK))).toBeInstanceOf(LlmTimeoutError);
    expect(await testTool.rejectionOf(llm.ping())).toBeInstanceOf(LlmTimeoutError);
    const stream = await testTool.rejectionOf(chunksOf(llm.stream(ASK)));
    expect((stream as LlmTimeoutError).params).toMatchObject({ op: 'stream', timeoutMs: 300 });
    await vi.waitFor(() => {
      expect(closed).toEqual(
        expect.arrayContaining(['/v1/chat/completions', '/v1/models', 'stream']),
      );
    });
    closed.length = 0;
    for await (const chunk of llm.stream(ASK)) {
      expect(chunk).toEqual({ type: 'text', text: 'Hel' });
      break;
    }
    await vi.waitFor(() => {
      expect(closed).toEqual(['stream']);
    });
  });
});

describe('[3.2] sealed fields', () => {
  it('[3.2.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmMistralConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    expect(sealed).toEqual(['apiKey', 'baseUrl']);
  });
});
