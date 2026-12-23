import type { ServerResponse } from 'node:http';
import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, DeveloperError, registry, Sealed } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmUnavailableError,
  llms,
  type LlmChunk,
  LlmTimeoutError,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm-testing';
import { testMatch, testTool } from '@leyyo/core/testing';
import {
  testKit,
  type TestHttpRequest,
  type TestHttpHandler,
  type TestHttpServer,
} from '@leyyo/test';
import { LLM_GOOGLE_CONFIG, LlmGoogle, LlmGoogleConfig } from '@leyyo/llm-google';
import { genai } from '@leyyo/llm-google/sdk';
import { gcpCredentials } from '@leyyo/cloud-gcp';
import { vitestKit } from '@leyyo/test/vitest';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against the Gemini API when LLM_GOOGLE_API_KEY is set; skipped otherwise.
const env = testTool.envOf('LLM_GOOGLE');
const apiKey = env['apiKey'];
const model = env['model'] ?? 'gemini-2.5-flash';
const embeddingModel = env['embeddingModel'] ?? 'gemini-embedding-001';

describe.skipIf(apiKey === undefined)('the shared suite on Google Gemini', () => {
  vitestKit.useRealRun({
    package: '@leyyo/llm-google',
    target: 'Google Gemini API',
    kind: 'account',
  });
  llmSuite(2, {
    attach: (name) => LlmGoogle.create(name).configure({ model, embeddingModel, apiKey }).attach(),
  });
});

/** Sends JSON with a status. */
const json = (response: ServerResponse, value: unknown, status = 200): void => {
  response.statusCode = status;
  response.setHeader('content-type', 'application/json');
  response.end(JSON.stringify(value));
};

/** An answer of `generateContent` with one candidate. */
const answerOf = (parts: unknown[], finishReason?: string): Record<string, unknown> => ({
  candidates: [
    { content: { role: 'model', parts }, ...(finishReason === undefined ? {} : { finishReason }) },
  ],
  usageMetadata: { promptTokenCount: 7, candidatesTokenCount: 4, thoughtsTokenCount: 2 },
  modelVersion: 'gemini-2.5-flash-001',
});

describe('Google Gemini', () => {
  let handler: TestHttpHandler = (_request, response) => {
    json(response, answerOf([{ text: 'Hello' }], 'STOP'));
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
  const opened = async (name: string, baseUrl = url): Promise<LlmGoogle> => {
    const llm = LlmGoogle.create(name)
      .configure({
        model: 'gemini-2.5-flash',
        embeddingModel: 'gemini-embedding-001',
        apiKey: 'none',
        baseUrl,
      })
      .attach();
    await llm.connect();
    return llm;
  };

  test('[llm-t175] a server that cannot be reached is LlmUnavailableError', async () => {
    const llm = await opened('missing', 'http://127.0.0.1:1');
    assert.ok(llm.native instanceof genai.GoogleGenAI);
    assert.equal(llm.tech, 'google');
    await assert.rejects(llm.ping(), LlmUnavailableError);
    await assert.rejects(
      llm.chat({ messages: [{ role: 'user', content: 'Hello' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t176] maps the errors by their status and message', async () => {
    const llm = await opened('errors');
    const statuses: [number, string, abstract new (...args: never[]) => object][] = [
      [401, 'no', LlmAuthenticationError],
      [403, 'no', LlmAuthenticationError],
      [400, 'API key not valid. Please pass a valid API key.', LlmAuthenticationError],
      [429, 'no', LlmQuotaError],
      [400, 'no', LlmRequestError],
      [404, 'no', LlmRequestError],
      [500, 'no', LlmUnavailableError],
      [503, 'no', LlmUnavailableError],
      [409, 'no', LlmProviderError],
    ];
    for (const [status, message, errorClass] of statuses) {
      handler = (_request, response) => {
        json(response, { error: { code: status, message, status: 'X' } }, status);
      };
      await assert.rejects(llm.chat({ messages: [{ role: 'user', content: 'Hi' }] }), errorClass);
    }
    // A slow call is a timeout of that call (504), never an unavailable provider.
    assert.ok(
      llm.mapError(new genai.ApiError({ message: 'x', status: 408 })) instanceof LlmTimeoutError,
    );
    assert.ok(
      llm.mapError(new genai.ApiError({ message: 'x', status: 504 })) instanceof LlmTimeoutError,
    );
    const reset = Object.assign(new Error('x'), { cause: { code: 'ECONNRESET' } });
    assert.ok(llm.mapError(reset) instanceof LlmUnavailableError);
    assert.ok(llm.mapError('plain') instanceof LlmProviderError);
  });

  test('[llm-t177] ping lists the models', async () => {
    const llm = await opened('ping');
    handler = (_request, response) => {
      json(response, { models: [] });
    };
    await llm.ping();
    assert.equal(server.requests.at(-1)?.method, 'GET');
    assert.match(server.requests.at(-1)?.url ?? '', /\/models\?pageSize=1$/);
  });

  test('[llm-t178] maps the request: system, images, tool calls, tool results, options', async () => {
    const llm = await opened('request');
    handler = (_request, response) => {
      json(response, answerOf([{ text: '{"city":"Paris"}' }], 'STOP'));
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
            { type: 'tool-call', id: 'call-1', name: 'get_weather', input: { city: 'Paris' } },
            { type: 'tool-call', id: 'leyyo-call-9', name: 'get_weather', input: { city: 'Rome' } },
          ],
        },
        {
          role: 'tool',
          content: [
            { type: 'tool-result', id: 'call-1', name: 'get_weather', output: 'sunny' },
            {
              type: 'tool-result',
              id: 'leyyo-call-9',
              name: 'get_weather',
              output: 'down',
              isError: true,
            },
          ],
        },
      ],
      tools: [
        {
          name: 'get_weather',
          description: 'The weather',
          parameters: { type: 'object', properties: { city: { type: 'string' } } },
        },
      ],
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
    testMatch.same(response.usage, { inputTokens: 7, outputTokens: 6, reasoningTokens: 2 });
    assert.equal(response.model, 'gemini-2.5-flash-001');
    const request = server.requests.at(-1);
    assert.match(request?.url ?? '', /\/models\/gemini-2\.5-flash:generateContent$/);
    testMatch.like(bodyOf(request), {
      systemInstruction: { parts: [{ text: 'Be exact.' }] },
      generationConfig: {
        maxOutputTokens: 50,
        temperature: 0.2,
        topP: 0.9,
        stopSequences: ['END'],
        responseMimeType: 'application/json',
        responseJsonSchema: { type: 'object', properties: { city: { type: 'string' } } },
      },
      toolConfig: { functionCallingConfig: { mode: 'ANY' } },
      tools: [
        {
          functionDeclarations: [
            {
              name: 'get_weather',
              description: 'The weather',
              parametersJsonSchema: { type: 'object', properties: { city: { type: 'string' } } },
            },
          ],
        },
      ],
    });
    testMatch.same(bodyOf(request)['contents'], [
      {
        role: 'user',
        parts: [{ text: 'Look' }, { inlineData: { mimeType: 'image/png', data: 'AAAA' } }],
      },
      {
        role: 'model',
        parts: [
          { text: 'Let me check.' },
          {
            functionCall: { id: 'call-1', name: 'get_weather', args: { city: 'Paris' } },
            thoughtSignature: 'skip_thought_signature_validator',
          },
          { functionCall: { name: 'get_weather', args: { city: 'Rome' } } },
        ],
      },
      {
        role: 'user',
        parts: [
          {
            functionResponse: { id: 'call-1', name: 'get_weather', response: { output: 'sunny' } },
          },
          { functionResponse: { name: 'get_weather', response: { error: 'down' } } },
        ],
      },
    ]);
  });

  test('[llm-t179] the tool choice of a name, auto and none', async () => {
    const llm = await opened('choice');
    handler = (_request, response) => {
      json(response, answerOf([{ text: 'ok' }], 'STOP'));
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    const messages = [{ role: 'user' as const, content: 'Hi' }];
    await llm.chat({ messages, tools, toolChoice: { name: 'get_weather' } });
    testMatch.same(bodyOf(server.requests.at(-1))['toolConfig'], {
      functionCallingConfig: { mode: 'ANY', allowedFunctionNames: ['get_weather'] },
    });
    await llm.chat({ messages, tools, toolChoice: 'none' });
    testMatch.same(bodyOf(server.requests.at(-1))['toolConfig'], {
      functionCallingConfig: { mode: 'NONE' },
    });
    await llm.chat({ messages, tools });
    testMatch.same(bodyOf(server.requests.at(-1))['toolConfig'], {
      functionCallingConfig: { mode: 'AUTO' },
    });
    await llm.chat({ messages });
    assert.equal(bodyOf(server.requests.at(-1))['tools'], undefined);
    assert.equal(bodyOf(server.requests.at(-1))['toolConfig'], undefined);
  });

  test('[llm-t180] maps the answer: calls with and without ids, signatures, thoughts, finishes', async () => {
    const llm = await opened('answer');
    handler = (_request, response) => {
      json(
        response,
        answerOf(
          [
            { text: 'thinking', thought: true },
            {
              functionCall: { id: 'g-1', name: 'get_weather', args: { city: 'Paris' } },
              thoughtSignature: 'sig-1',
            },
            { functionCall: { name: 'get_weather', args: { city: 'Rome' } } },
          ],
          'STOP',
        ),
      );
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    const response = await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools });
    assert.equal(response.finish, 'tool-calls');
    assert.equal(response.text, '');
    testMatch.same(
      response.toolCalls.map((c) => [c.id, c.input]),
      [
        ['g-1', { city: 'Paris' }],
        [testMatch.text(/^leyyo-call-[0-9a-f-]{36}$/), { city: 'Rome' }],
      ],
    );

    // The signature of the call goes back with it.
    handler = (_request, res) => {
      json(res, answerOf([{ text: 'ok' }], 'STOP'));
    };
    await llm.chat({
      messages: [
        { role: 'user', content: 'Hi' },
        response.message,
        {
          role: 'tool',
          content: response.toolCalls.map((c) => ({
            type: 'tool-result' as const,
            id: c.id,
            name: c.name,
            output: 'sunny',
          })),
        },
      ],
      tools,
    });
    const contents = bodyOf(server.requests.at(-1))['contents'] as { parts: unknown[] }[];
    testMatch.like(contents[1]?.parts[0], { thoughtSignature: 'sig-1' });

    const finishes: [string | undefined, string][] = [
      ['MAX_TOKENS', 'length'],
      ['SAFETY', 'content-filter'],
      ['MALFORMED_FUNCTION_CALL', 'other'],
      ['STOP', 'stop'],
      [undefined, 'stop'],
    ];
    for (const [reason, finish] of finishes) {
      handler = (_request, res) => {
        json(res, answerOf([{ text: 'Hel' }, { text: 'lo' }], reason));
      };
      const answer = await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
      assert.equal(answer.finish, finish);
      assert.equal(answer.text, 'Hello');
    }

    handler = (_request, res) => {
      json(res, { promptFeedback: { blockReason: 'SAFETY' }, usageMetadata: {} });
    };
    const blocked = await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    assert.equal(blocked.finish, 'content-filter');
    testMatch.same(blocked.usage, { inputTokens: 0, outputTokens: 0 });

    handler = (_request, res) => {
      json(res, { candidates: [] });
    };
    assert.equal((await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] })).finish, 'other');
  });

  test('[llm-t181] streams text, tool calls and the usage', async () => {
    const llm = await opened('stream');
    handler = (request, response) => {
      assert.match(request.url, /:streamGenerateContent\?alt=sse$/);
      response.setHeader('content-type', 'text/event-stream');
      const chunk = (value: unknown): string => `data: ${JSON.stringify(value)}\n\n`;
      response.write(
        chunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'Hel' }] } }] }),
      );
      response.write(
        chunk({ candidates: [{ content: { role: 'model', parts: [{ text: 'lo' }] } }] }),
      );
      response.write(
        chunk({
          candidates: [
            {
              content: {
                role: 'model',
                parts: [{ functionCall: { name: 'get_weather', args: { city: 'Paris' } } }],
              },
              finishReason: 'STOP',
            },
          ],
          usageMetadata: { promptTokenCount: 9, candidatesTokenCount: 5 },
          modelVersion: 'gemini-2.5-flash-001',
        }),
      );
      response.end();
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
    assert.equal(last.response.model, 'gemini-2.5-flash-001');
    testMatch.same(
      last.response.toolCalls.map((c) => c.input),
      [{ city: 'Paris' }],
    );
  });

  test('[llm-t182] embeds texts in one batch request', async () => {
    const llm = await opened('embed');
    handler = (_request, response) => {
      json(response, { embeddings: [{ values: [1, 0] }, { values: [0, 1] }] });
    };
    const response = await llm.embed({ inputs: ['a', 'b'], dimensions: 2 });
    testMatch.same(response.vectors, [
      [1, 0],
      [0, 1],
    ]);
    assert.equal(response.inputTokens, 0);
    const request = server.requests.at(-1);
    assert.match(request?.url ?? '', /\/models\/gemini-embedding-001:batchEmbedContents$/);
    const requests = bodyOf(request)['requests'] as Record<string, unknown>[];
    assert.equal(requests.length, 2);
    testMatch.like(requests[0], { content: { parts: [{ text: 'a' }] } });
    assert.ok(JSON.stringify(requests[0]).includes('"outputDimensionality":2'));
  });

  test('[llm-t183] reads LLM_GOOGLE_* with the keys of Vertex AI; the flag is always given', async () => {
    vi.stubEnv('GOOGLE_CLOUD_PROJECT', 'my-project');
    const vertex = LlmGoogle.create().configure(LLM_GOOGLE_CONFIG).attach();
    config.load({
      sources: [
        testTool.source({
          LLM_GOOGLE_IS_VERTEX: 'true',
          GOOGLE_CLOUD_PROJECT: 'my-project',
          LLM_GOOGLE_LOCATION: 'europe-west4',
          LLM_GOOGLE_MODEL: 'gemini-2.5-pro',
        }),
      ],
    });
    testMatch.like(vertex.$leyyo.options(), {
      isVertex: true,
      project: 'my-project',
      location: 'europe-west4',
      model: 'gemini-2.5-pro',
    });
    await vertex.connect();
    assert.equal(vertex.native.vertexai, true);
    const gemini = LlmGoogle.create('gemini').configure({ apiKey: 'key', model: 'm' }).attach();
    vi.stubEnv('GOOGLE_GENAI_USE_VERTEXAI', 'true');
    await gemini.connect();
    assert.equal(gemini.native.vertexai, false);
  });

  test('[llm-t184] images and files inline or by address; thinking with its thoughts', async () => {
    const llm = await opened('media');
    handler = (_request, response) => {
      json(response, {
        ...answerOf([{ text: 'Plan', thought: true }, { text: 'Done' }], 'STOP'),
        usageMetadata: {
          promptTokenCount: 9,
          candidatesTokenCount: 1,
          thoughtsTokenCount: 3,
          cachedContentTokenCount: 4,
        },
      });
    };
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'image', url: 'https://example.com/a.png', mediaType: 'image/png' },
            { type: 'file', mediaType: 'application/pdf', data: 'JVBE' },
            { type: 'file', mediaType: 'text/csv', url: 'gs://bucket/a.csv', name: 'a.csv' },
          ],
        },
        {
          role: 'assistant',
          content: [
            { type: 'reasoning', text: 'Before' },
            { type: 'text', text: 'Hm' },
          ],
        },
        { role: 'user', content: 'Go on' },
      ],
      reasoning: { budgetTokens: 2048 },
      promptCache: true,
    });
    assert.equal(response.reasoning, 'Plan');
    assert.equal(response.text, 'Done');
    testMatch.same(response.usage, {
      inputTokens: 9,
      outputTokens: 4,
      cachedInputTokens: 4,
      reasoningTokens: 3,
    });
    const body = bodyOf(server.requests.at(-1));
    testMatch.same((body['contents'] as unknown[]).slice(0, 2), [
      {
        role: 'user',
        parts: [
          { fileData: { fileUri: 'https://example.com/a.png', mimeType: 'image/png' } },
          { inlineData: { mimeType: 'application/pdf', data: 'JVBE' } },
          {
            fileData: { fileUri: 'gs://bucket/a.csv', mimeType: 'text/csv', displayName: 'a.csv' },
          },
        ],
      },
      { role: 'model', parts: [{ text: 'Hm' }] },
    ]);
    testMatch.like(body['generationConfig'], {
      thinkingConfig: { includeThoughts: true, thinkingBudget: 2048 },
    });
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: { effort: 'low' } });
    testMatch.like(bodyOf(server.requests.at(-1))['generationConfig'], {
      thinkingConfig: { includeThoughts: true, thinkingLevel: 'LOW' },
    });
    await assert.rejects(
      llm.chat({
        messages: [{ role: 'user', content: [{ type: 'image', url: 'https://example.com/a' }] }],
      }),
      DeveloperError,
    );
  });

  test('[llm-t185] streams the thoughts as reasoning; maxRetries sets the attempts', async () => {
    const llm = await opened('thoughts');
    handler = (_request, response) => {
      response.setHeader('content-type', 'text/event-stream');
      for (const parts of [
        [{ text: 'Pl', thought: true }],
        [{ text: 'an', thought: true }],
        [{ text: 'Ok' }],
      ]) {
        response.write(`data: ${JSON.stringify(answerOf(parts))}\n\n`);
      }
      response.end(`data: ${JSON.stringify(answerOf([], 'STOP'))}\n\n`);
    };
    const chunks: LlmChunk[] = [];
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Hi' }],
      reasoning: {},
    })) {
      chunks.push(chunk);
    }
    testMatch.same(chunks.slice(0, 3), [
      { type: 'reasoning', text: 'Pl' },
      { type: 'reasoning', text: 'an' },
      { type: 'text', text: 'Ok' },
    ]);
    testMatch.like(chunks.at(-1), {
      type: 'done',
      response: { reasoning: 'Plan', text: 'Ok' },
    });
    const retrying = LlmGoogle.create('retrying')
      .configure({ model: 'gemini-2.5-flash', apiKey: 'none', baseUrl: url, maxRetries: 2 })
      .native({ httpOptions: { retryOptions: { initialDelay: 0.01, maxDelay: 0.02 } } })
      .attach();
    await retrying.connect();
    let failures = 2;
    handler = (_request, response) => {
      if (failures-- > 0) {
        json(response, { error: { code: 503, message: 'busy', status: 'UNAVAILABLE' } }, 503);
      } else {
        json(response, answerOf([{ text: 'Back' }], 'STOP'));
      }
    };
    const count = server.requests.length;
    assert.equal(
      (await retrying.chat({ messages: [{ role: 'user', content: 'Hi' }] })).text,
      'Back',
    );
    assert.equal(server.requests.length - count, 3);
  });

  test('[llm-t186] recordings inline or by address; another audio type is refused', async () => {
    const llm = await opened('audio');
    handler = (_request, response) => {
      json(response, answerOf([{ text: 'Heard' }], 'STOP'));
    };
    assert.equal(llm.hasAudioUrls, true);
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Transcribe' },
            { type: 'audio', mediaType: 'audio/mpeg', data: 'SUQz' },
            { type: 'audio', mediaType: 'audio/flac', url: 'gs://bucket/a.flac' },
          ],
        },
      ],
    });
    assert.equal(response.text, 'Heard');
    testMatch.same((bodyOf(server.requests.at(-1))['contents'] as unknown[])[0], {
      role: 'user',
      parts: [
        { text: 'Transcribe' },
        { inlineData: { mimeType: 'audio/mpeg', data: 'SUQz' } },
        { fileData: { fileUri: 'gs://bucket/a.flac', mimeType: 'audio/flac' } },
      ],
    });
    const count = server.requests.length;
    await assert.rejects(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'audio', mediaType: 'audio/webm', data: 'GkXf' }] },
        ],
      }),
      DeveloperError,
    );
    assert.equal(server.requests.length, count);
  });

  test('[llm-t187] the thought signature travels in the message, so another process sends it back', async () => {
    const first = await opened('first');
    handler = (_request, response) => {
      json(
        response,
        answerOf(
          [
            {
              functionCall: { name: 'get_weather', args: { city: 'Paris' } },
              thoughtSignature: 's1',
            },
            {
              functionCall: { name: 'get_weather', args: { city: 'Rome' } },
              thoughtSignature: 's2',
            },
          ],
          'STOP',
        ),
      );
    };
    const tools = [{ name: 'get_weather', description: 'The weather' }];
    const response = await first.chat({ messages: [{ role: 'user', content: 'Hi' }], tools });
    testMatch.like(response.message.content, [
      { type: 'tool-call', signature: 's1' },
      { type: 'tool-call', signature: 's2' },
    ]);
    const [a, b] = response.toolCalls;
    assert.notEqual(a?.id, b?.id);
    // A connection of its own stands for another process: it has seen none of these calls.
    const second = await opened('second');
    handler = (_request, res) => {
      json(res, answerOf([{ text: 'ok' }], 'STOP'));
    };
    await second.chat({
      messages: [
        { role: 'user', content: 'Hi' },
        JSON.parse(JSON.stringify(response.message)) as typeof response.message,
        {
          role: 'tool',
          content: response.toolCalls.map((c) => ({
            type: 'tool-result' as const,
            id: c.id,
            name: c.name,
            output: 'sunny',
          })),
        },
      ],
      tools,
    });
    const contents = bodyOf(server.requests.at(-1))['contents'] as { parts: unknown[] }[];
    testMatch.like(contents[1]?.parts, [{ thoughtSignature: 's1' }, { thoughtSignature: 's2' }]);
  });

  test('[llm-t188] a stream that ends without a finish reason is cut, never STOP', async () => {
    const llm = await opened('cut');
    handler = (_request, response) => {
      response.setHeader('content-type', 'text/event-stream');
      response.end(`data: ${JSON.stringify(answerOf([{ text: 'Hel' }]))}\n\n`);
    };
    const ask = { messages: [{ role: 'user' as const, content: 'Hi' }] };
    const cut = await testTool.rejectionOf(
      (async () => {
        for await (const chunk of llm.stream(ask)) {
          testMatch.same(chunk, { type: 'text', text: 'Hel' });
        }
      })(),
    );
    assert.ok(cut instanceof LlmProviderError);
    testMatch.like(cut.params, { op: 'stream', reason: 'truncated' });
    handler = (_request, response) => {
      response.setHeader('content-type', 'text/event-stream');
      response.end();
    };
    const empty = await testTool.rejectionOf(llm.stream(ask).next());
    testMatch.like((empty as LlmProviderError).params, { reason: 'truncated' });
  });

  test('[llm-t189] a server that stalls after its headers times out and sees the request closed; so does a stream the caller leaves', async () => {
    const closed: string[] = [];
    handler = (request, response) => {
      const isStream = request.url.includes(':streamGenerateContent');
      response.on('close', () => {
        closed.push(isStream ? 'stream' : request.path.replace(/^.*[/:]/, ''));
      });
      response.writeHead(200, {
        'content-type': isStream ? 'text/event-stream' : 'application/json',
      });
      if (isStream) {
        response.write(`data: ${JSON.stringify(answerOf([{ text: 'Hel' }]))}\n\n`);
      } else {
        response.flushHeaders();
      }
    };
    const llm = LlmGoogle.create('stalling')
      .configure({
        model: 'gemini-2.5-flash',
        apiKey: 'none',
        baseUrl: url,
        maxRetries: 0,
        timeoutMs: 300,
        streamIdleTimeoutMs: 300,
        pingTimeoutMs: 300,
      })
      .attach();
    await llm.connect();
    const ask = { messages: [{ role: 'user' as const, content: 'Hi' }] };
    const chat = await testTool.rejectionOf(llm.chat(ask));
    assert.ok(chat instanceof LlmTimeoutError);
    testMatch.like(chat.params, { op: 'chat', timeoutMs: 300 });
    assert.ok((await testTool.rejectionOf(llm.ping())) instanceof LlmTimeoutError);
    const stream = await testTool.rejectionOf(
      (async () => {
        for await (const chunk of llm.stream(ask)) {
          assert.equal(chunk.type, 'text');
        }
      })(),
    );
    testMatch.like((stream as LlmTimeoutError).params, { op: 'stream', timeoutMs: 300 });
    await vi.waitFor(() => {
      testMatch.same(closed, testMatch.someOf(['generateContent', 'models', 'stream']));
    });
    closed.length = 0;
    for await (const chunk of llm.stream(ask)) {
      testMatch.same(chunk, { type: 'text', text: 'Hel' });
      break;
    }
    await vi.waitFor(() => {
      testMatch.same(closed, ['stream']);
    });
  });

  test('[llm-t190] the credential fields of @leyyo/cloud-gcp are read under LLM_GOOGLE_*', () => {
    const llm = LlmGoogle.create().configure(LLM_GOOGLE_CONFIG).attach();
    config.load({
      sources: [
        testTool.source({
          LLM_GOOGLE_IS_VERTEX: 'true',
          LLM_GOOGLE_PROJECT: 'vertex-project',
          LLM_GOOGLE_IMPERSONATE_SERVICE_ACCOUNT: 'llm@p.iam.gserviceaccount.com',
          LLM_GOOGLE_CREDENTIALS_JSON: '{"type":"service_account"}',
        }),
      ],
    });
    testMatch.like(llm.$leyyo.options(), {
      project: 'vertex-project',
      impersonateServiceAccount: 'llm@p.iam.gserviceaccount.com',
      credentialsJson: '{"type":"service_account"}',
    });
  });

  test('[llm-t191] on Vertex AI cloud-gcp logs in only with a source, with project as the project of the credentials', async () => {
    const client = { name: 'auth-client' };
    const authOf = vi
      .spyOn(gcpCredentials, 'authOf')
      .mockResolvedValue({ getClient: () => Promise.resolve(client) } as never);
    try {
      const adc = LlmGoogle.create('adc')
        .configure({ isVertex: true, project: 'p', location: 'global', model: 'm' })
        .attach();
      await adc.connect();
      assert.equal(authOf.mock.calls.length, 0);
      const own = LlmGoogle.create('own')
        .configure({
          isVertex: true,
          project: 'p',
          location: 'global',
          model: 'm',
          impersonateServiceAccount: 'llm@p.iam.gserviceaccount.com',
        })
        .attach();
      await own.connect();
      assert.equal(authOf.mock.calls.length, 1);
      testMatch.like(authOf.mock.calls[0]?.[0], {
        projectId: 'p',
        impersonateServiceAccount: 'llm@p.iam.gserviceaccount.com',
      });
      const withLogin = LlmGoogle.create('native')
        .configure({ isVertex: true, project: 'p', model: 'm', impersonateServiceAccount: 'a@p' })
        .native({ googleAuthOptions: { authClient: { name: 'own' } as never } })
        .attach();
      await withLogin.connect();
      assert.equal(authOf.mock.calls.length, 1);
    } finally {
      authOf.mockRestore();
    }
  });

  test('[llm-t192] credential options with an API key, or on the Gemini API, are developer errors', async () => {
    const withKey = LlmGoogle.create('with-key')
      .configure({ isVertex: true, apiKey: 'key', impersonateServiceAccount: 'a@p', model: 'm' })
      .attach();
    assert.equal(
      await testTool.rejectionCodeOf(withKey.connect()),
      'leyyo.llm.google.repeated-credential',
    );
    const gemini = LlmGoogle.create('gemini-credentials')
      .configure({ credentialsJson: '{"type":"service_account"}', model: 'm' })
      .attach();
    assert.equal(
      await testTool.rejectionCodeOf(gemini.connect()),
      'leyyo.llm.google.credentials-without-vertex',
    );
  });
});

describe('sealed fields', () => {
  test('[llm-t193] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmGoogleConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, [
      'apiKey',
      'baseUrl',
      'credentialsJson',
      'impersonateServiceAccount',
      'isVertex',
      'location',
      'project',
      'projectId',
    ]);
  });
});
