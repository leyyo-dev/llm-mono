import { afterAll, afterEach, beforeAll, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { testMatch, testTool } from '@leyyo/core/testing';
import { LlmProviderError, LlmQuotaError, llms, type LlmChunk } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm-testing';
import { testKit, type TestHttpServer } from '@leyyo/test';
import { LlmCohere } from '@leyyo/llm-cohere';
import { vitestKit } from '@leyyo/test/vitest';

// Real runs wait for an account: LLM_COHERE_API_KEY (with _MODEL).
const env = testTool.envOf('LLM_COHERE');

describe.skipIf(env['apiKey'] === undefined)(
  'the shared suite on Cohere, real run (waits for a Cohere account: LLM_COHERE_API_KEY)',
  () => {
    vitestKit.useRealRun({
      package: '@leyyo/llm-cohere',
      target: 'Cohere API v2',
      kind: 'account',
    });
    llmSuite(2, {
      attach: (name) =>
        LlmCohere.create(name)
          .configure({ apiKey: env['apiKey'], model: env['model'] ?? 'command-r7b-12-2024' })
          .attach(),
    });
  },
);

/** The events of a streamed answer, as Cohere's docs show them. */
const EVENTS: Record<string, unknown>[] = [
  {
    type: 'message-start',
    id: 'm1',
    delta: { message: { role: 'assistant', content: [], tool_plan: '', tool_calls: [] } },
  },
  { type: 'content-start', index: 0, delta: { message: { content: { type: 'text', text: '' } } } },
  { type: 'content-delta', index: 0, delta: { message: { content: { text: 'Hel' } } } },
  { type: 'content-delta', index: 0, delta: { message: { content: { text: 'lo' } } } },
  { type: 'content-end', index: 0 },
  {
    type: 'message-end',
    delta: {
      finish_reason: 'COMPLETE',
      usage: {
        billed_units: { input_tokens: 5, output_tokens: 2 },
        tokens: { input_tokens: 70, output_tokens: 2 },
      },
    },
  },
];

/** The events of a stream that calls a tool. */
const TOOL_EVENTS: Record<string, unknown>[] = [
  { type: 'message-start', id: 'm2', delta: { message: { role: 'assistant' } } },
  { type: 'tool-plan-delta', delta: { message: { tool_plan: 'I will look it up.' } } },
  {
    type: 'tool-call-start',
    index: 0,
    delta: {
      message: {
        tool_calls: {
          id: 'get_weather_1',
          type: 'function',
          function: { name: 'get_weather', arguments: '' },
        },
      },
    },
  },
  {
    type: 'tool-call-delta',
    index: 0,
    delta: { message: { tool_calls: { function: { arguments: '{"city":' } } } },
  },
  {
    type: 'tool-call-delta',
    index: 0,
    delta: { message: { tool_calls: { function: { arguments: '"Paris"}' } } } },
  },
  { type: 'tool-call-end', index: 0 },
  { type: 'message-end', delta: { finish_reason: 'TOOL_CALL' } },
];

describe('the chat of Cohere on a fake server', () => {
  let server: TestHttpServer;
  let events: Record<string, unknown>[] = EVENTS;
  let reply: Record<string, unknown> = {};
  let status = 200;

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      if (status !== 200) {
        return { status, headers: { 'retry-after': '1' }, body: { message: 'too many' } };
      }
      if ((request.body as { stream?: boolean }).stream === true) {
        response.setHeader('content-type', 'text/event-stream');
        for (const event of events) {
          response.write(`event: ${String(event['type'])}\ndata: ${JSON.stringify(event)}\n\n`);
        }
        response.end();
        return undefined;
      }
      return { body: reply };
    });
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    events = EVENTS;
    status = 200;
    llms.$testReset();
  });

  /** An open connection to the fake server. */
  const cohere = async (): Promise<LlmCohere> => {
    const llm = LlmCohere.create()
      .configure({ apiKey: 'key-1', baseUrl: server.url, model: 'command-a-03-2025' })
      .attach();
    await llm.connect();
    return llm;
  };

  test('[llm-t358] chats on /v2/chat: the system prompt, images, the options and the answer with its tokens', async () => {
    const llm = await cohere();
    assert.equal(llm.hasChat, true);
    reply = {
      id: 'c1',
      finish_reason: 'MAX_TOKENS',
      message: {
        role: 'assistant',
        content: [
          { type: 'thinking', thinking: 'Short.' },
          { type: 'text', text: 'Hi there' },
        ],
      },
      usage: { tokens: { input_tokens: 12, output_tokens: 3 } },
    };
    const response = await llm.chat({
      system: 'Be brief.',
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Hi' },
            { type: 'image', mediaType: 'image/png', data: 'AAAA' },
            { type: 'image', url: 'https://img.example/a.png' },
          ],
        },
      ],
      maxTokens: 50,
      temperature: 0.2,
      topP: 0.9,
      stop: ['END'],
      reasoning: { budgetTokens: 2048 },
    });
    testMatch.like(response, {
      model: 'command-a-03-2025',
      text: 'Hi there',
      finish: 'length',
      usage: { inputTokens: 12, outputTokens: 3 },
    });
    testMatch.like(server.requests.at(-1), {
      path: '/v2/chat',
      headers: { authorization: 'Bearer key-1' },
      body: {
        model: 'command-a-03-2025',
        messages: [
          { role: 'system', content: 'Be brief.' },
          {
            role: 'user',
            content: [
              { type: 'text', text: 'Hi' },
              { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
              { type: 'image_url', image_url: { url: 'https://img.example/a.png' } },
            ],
          },
        ],
        max_tokens: 50,
        temperature: 0.2,
        p: 0.9,
        stop_sequences: ['END'],
        thinking: { type: 'enabled', token_budget: 2048 },
      },
    });
    reply = { message: { content: [{ type: 'text', text: '{"city":"Paris"}' }] } };
    const structured = await llm.chat({
      messages: [{ role: 'user', content: 'Where?' }],
      output: { schema: { type: 'object', properties: { city: { type: 'string' } } } },
    });
    testMatch.same(structured.output, { city: 'Paris' });
    testMatch.like(server.requests.at(-1)?.body, {
      response_format: { type: 'json_object', json_schema: { type: 'object' } },
    });
    assert.equal(structured.finish, 'stop');
    assert.equal(structured.usage.inputTokens, 0);
  });

  test('[llm-t359] runs tools: the plan and the calls come back, the results go as documents', async () => {
    const llm = await cohere();
    reply = {
      finish_reason: 'TOOL_CALL',
      message: {
        role: 'assistant',
        tool_plan: 'I will look it up.',
        tool_calls: [
          {
            id: 'get_weather_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
          },
        ],
      },
      usage: { billed_units: { input_tokens: 9, output_tokens: 4 } },
    };
    const tools = [
      {
        name: 'get_weather',
        description: 'The weather of a city',
        parameters: { type: 'object', properties: { city: { type: 'string' } } },
      },
      { name: 'other', description: 'Another tool' },
    ] as const;
    const asked = await llm.chat({
      messages: [{ role: 'user', content: 'Weather in Paris?' }],
      tools,
      toolChoice: { name: 'get_weather' },
    });
    testMatch.like(asked, {
      text: 'I will look it up.',
      finish: 'tool-calls',
      toolCalls: [{ id: 'get_weather_1', name: 'get_weather', input: { city: 'Paris' } }],
      usage: { inputTokens: 9, outputTokens: 4 },
    });
    testMatch.like(server.requests.at(-1)?.body, {
      tools: [{ type: 'function', function: { name: 'get_weather' } }],
      tool_choice: 'REQUIRED',
    });
    assert.equal((server.requests.at(-1)?.body as { tools: unknown[] }).tools.length, 1);
    reply = { finish_reason: 'COMPLETE', message: { content: [{ type: 'text', text: 'Sunny' }] } };
    const answered = await llm.chat({
      messages: [
        { role: 'user', content: 'Weather in Paris?' },
        {
          role: 'assistant',
          content: [
            { type: 'text', text: 'I will look it up.' },
            {
              type: 'tool-call',
              id: 'get_weather_1',
              name: 'get_weather',
              input: { city: 'Paris' },
            },
          ],
        },
        {
          role: 'tool',
          content: [
            { type: 'tool-result', id: 'get_weather_1', name: 'get_weather', output: 'sunny' },
          ],
        },
        { role: 'assistant', content: 'Sunny' },
        { role: 'user', content: 'Thanks' },
      ],
      tools,
      toolChoice: 'none',
    });
    assert.equal(answered.text, 'Sunny');
    testMatch.like(server.requests.at(-1)?.body, {
      tool_choice: 'NONE',
      messages: [
        { role: 'user' },
        {
          role: 'assistant',
          tool_plan: 'I will look it up.',
          tool_calls: [
            {
              id: 'get_weather_1',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
            },
          ],
        },
        {
          role: 'tool',
          tool_call_id: 'get_weather_1',
          content: [{ type: 'document', document: { data: 'sunny' } }],
        },
        { role: 'assistant', content: [{ type: 'text', text: 'Sunny' }] },
        { role: 'user' },
      ],
    });
    assert.equal('tools' in (server.requests.at(-1)?.body as object), false);
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], tools, toolChoice: 'required' });
    testMatch.like(server.requests.at(-1)?.body, { tool_choice: 'REQUIRED' });
  });

  test('[llm-t360] streams the text, the plan and the tool calls from the server-sent events', async () => {
    const llm = await cohere();
    const chunks: LlmChunk[] = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    testMatch.like(chunks, [
      { type: 'text', text: 'Hel' },
      { type: 'text', text: 'lo' },
      { type: 'done', response: { text: 'Hello', finish: 'stop', usage: { inputTokens: 70 } } },
    ]);
    testMatch.like(server.requests.at(-1), {
      headers: { accept: 'text/event-stream' },
      body: { stream: true },
    });
    events = TOOL_EVENTS;
    const tooled: LlmChunk[] = [];
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Weather?' }],
      tools: [{ name: 'get_weather', description: 'The weather' }],
    })) {
      tooled.push(chunk);
    }
    testMatch.like(tooled.at(-1), {
      type: 'done',
      response: {
        text: 'I will look it up.',
        finish: 'tool-calls',
        toolCalls: [{ id: 'get_weather_1', name: 'get_weather', input: { city: 'Paris' } }],
      },
    });
  });

  test('[llm-t386] an event that comes in many small pieces is read in linear time, its text whole', async () => {
    const text = 'ab\u00e7 '.repeat(4_000_000);
    const events = [
      { type: 'content-delta', index: 0, delta: { message: { content: { text } } } },
      { type: 'message-end', delta: { finish_reason: 'COMPLETE' } },
    ];
    const bytes = Buffer.from(events.map((e) => `data: ${JSON.stringify(e)}\r\n\r\n`).join(''));
    let at = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        controller.enqueue(bytes.subarray(at, (at += 1024)));
        if (at >= bytes.length) {
          controller.close();
        }
      },
    });
    const llm = LlmCohere.create('pieces')
      .configure({ apiKey: 'key-1', model: 'command-a-03-2025' })
      .native({ fetch: () => Promise.resolve(new Response(body)) })
      .attach();
    await llm.connect();
    let read = 0;
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      read += chunk.type === 'text' ? chunk.text.length : 0;
    }
    assert.equal(read, text.length);
  });

  test('[llm-t361] a stream without message-end is truncated; an error status is mapped', async () => {
    const llm = await cohere();
    events = EVENTS.slice(0, 3);
    const chunks: LlmChunk[] = [];
    const cut = await testTool.rejectionOf(
      (async () => {
        for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
          chunks.push(chunk);
        }
      })(),
    );
    assert.ok(cut instanceof LlmProviderError);
    assert.equal(cut.params['reason'], 'truncated');
    assert.equal(chunks.length, 1);
    status = 429;
    const quota = await testTool.rejectionOf(
      llm.chat({ messages: [{ role: 'user', content: 'Hi' }] }),
    );
    assert.ok(quota instanceof LlmQuotaError);
    assert.equal(quota.params['retryAfterMs'], 1000);
  });
});
