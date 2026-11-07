import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import {
  LlmAuthenticationError,
  LlmQuotaError,
  LlmRequestError,
  LlmUnavailableError,
  llms,
} from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { OpenAiLlmModel, openai } from '@leyyo/llm-openai';

const apiKey = process.env['OPENAI_API_KEY'];
const url = process.env['OPENAI_URL'];
const model = process.env['OPENAI_MODEL'] ?? 'gpt-5-mini';
const embeddingModel = process.env['OPENAI_EMBEDDING_MODEL'] ?? 'text-embedding-3-small';

describe.skipIf(apiKey === undefined && url === undefined)('[2] the shared suite on OpenAI', () => {
  llmSuite(2, {
    attach: (name) =>
      OpenAiLlmModel.create(name)
        .llm({ model, embeddingModel })
        .openai({ apiKey: apiKey ?? 'none', ...(url === undefined ? {} : { baseURL: url }) })
        .attach(),
  });
});

describe('[3.1] OpenAI', () => {
  afterEach(() => {
    llms.$testReset();
  });

  /** An attached model on a client of its own. */
  const attached = (name: string, baseURL = 'http://127.0.0.1:1'): OpenAiLlmModel =>
    OpenAiLlmModel.create(name)
      .llm({ model: 'gpt-5-mini' })
      .openai({ apiKey: 'none', baseURL, maxRetries: 0 })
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

  it('[3.1.3] an Azure model takes the options of AzureOpenAI', async () => {
    const llm = OpenAiLlmModel.create('azure')
      .llm({ model: 'gpt-5-mini' })
      .azure({ endpoint: 'http://127.0.0.1:1', apiKey: 'none', apiVersion: '2025-04-01-preview' })
      .attach();
    await llm.connect();
    expect(llm.native).toBeInstanceOf(openai.AzureOpenAI);
    expect(llm.tech).toBe('openai');
  });
});

describe('[3.2] the Chat Completions API', () => {
  /** What the fake server answers next, by path; a function gets the request body. */
  const answers = new Map<string, (body: Record<string, unknown>) => string>();
  const bodies: Record<string, unknown>[] = [];
  let server: Server;
  let url = '';

  beforeAll(async () => {
    server = createServer((request, response) => {
      let body = '';
      request.on('data', (chunk: Buffer) => {
        body += chunk.toString();
      });
      request.on('end', () => {
        const parsed = (body === '' ? {} : JSON.parse(body)) as Record<string, unknown>;
        bodies.push(parsed);
        const answer = answers.get(request.url ?? '');
        const isStream = parsed['stream'] === true;
        response.setHeader('content-type', isStream ? 'text/event-stream' : 'application/json');
        response.end(answer?.(parsed) ?? '{}');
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
    answers.clear();
  });

  /** An open model on the fake server. */
  const opened = async (): Promise<OpenAiLlmModel> => {
    const llm = OpenAiLlmModel.create('fake')
      .llm({ model: 'gpt-x', embeddingModel: 'emb-x' })
      .openai({ apiKey: 'none', baseURL: url, maxRetries: 0 })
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
            { id: 'c2', type: 'function', function: { name: 'list', arguments: 'not json' } },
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
    const schema = { type: 'object', properties: { a: { type: 'number' } } };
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
      } else {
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
});
