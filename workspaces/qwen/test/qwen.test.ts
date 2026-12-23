import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, DeveloperError, registry, Sealed } from '@leyyo/core';
import { LlmUnavailableError, llms } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm-testing';
import { testMatch, testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import { LLM_QWEN_CONFIG, LlmQwen, LlmQwenConfig } from '@leyyo/llm-qwen';
import { vitestKit } from '@leyyo/test/vitest';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against Model Studio when LLM_QWEN_API_KEY is set (with LLM_QWEN_REGION for a key of
// mainland China); skipped otherwise.
const env = testTool.envOf('LLM_QWEN');

describe.skipIf(env['apiKey'] === undefined)('the shared suite on Qwen', () => {
  vitestKit.useRealRun({
    package: '@leyyo/llm-qwen',
    target: 'Qwen on Alibaba Cloud Model Studio (DashScope, OpenAI-compatible API v1)',
    kind: 'account',
  });
  llmSuite(2, {
    attach: (name) =>
      LlmQwen.create(name)
        .configure({
          model: env['model'] ?? 'qwen-plus',
          embeddingModel: env['embeddingModel'] ?? 'text-embedding-v4',
          apiKey: env['apiKey'],
          region: env['region'] === 'china' ? 'china' : 'international',
        })
        .attach(),
  });
});

describe('Qwen', () => {
  const bodies: Record<string, unknown>[] = [];
  let server: TestHttpServer;
  let url = '';

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      bodies.push(bodyOf(request));
      response.setHeader('content-type', 'application/json');
      response.end(
        JSON.stringify({
          id: 'x',
          object: 'chat.completion',
          created: 0,
          model: 'qwen-plus',
          choices: [
            {
              index: 0,
              message: { role: 'assistant', content: '{"city":"Paris"}' },
              finish_reason: 'stop',
            },
          ],
          usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
        }),
      );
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
  });

  test('[llm-t267] sends max_tokens and asks for a JSON object with the schema in the system prompt', async () => {
    const llm = LlmQwen.create('local')
      .configure({ model: 'qwen-plus', apiKey: 'none', baseUrl: url })
      .attach();
    await llm.connect();
    const response = await llm.chat({
      system: 'Be exact.',
      messages: [{ role: 'user', content: 'Paris' }],
      maxTokens: 20,
      output: { schema: { type: 'object', properties: { city: { type: 'string' } } } },
    });
    testMatch.same(response.output, { city: 'Paris' });
    testMatch.same(response.usage, { inputTokens: 5, outputTokens: 3 });
    const body = bodies.at(-1);
    testMatch.like(body, { model: 'qwen-plus', max_tokens: 20 });
    testMatch.same(body?.['response_format'], { type: 'json_object' });
    const messages = body?.['messages'] as { role: string; content: string }[];
    assert.equal(messages[0]?.role, 'system');
    assert.match(messages[0].content, /^Be exact\.\n\nAnswer only with a JSON object/);
    assert.ok(messages[0].content.includes('"city"'));
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    assert.equal(bodies.at(-1)?.['response_format'], undefined);
    assert.equal(llm.tech, 'qwen');
  });

  test('[llm-t268] the region picks the address; a server that cannot be reached is unavailable', async () => {
    const china = LlmQwen.create('china')
      .configure({ model: 'qwen-plus', apiKey: 'x', region: 'china' })
      .attach();
    await china.connect();
    assert.equal(china.native.baseURL, 'https://dashscope.aliyuncs.com/compatible-mode/v1');
    const missing = LlmQwen.create('missing')
      .configure({ model: 'qwen-plus', apiKey: 'x' })
      .native({ baseURL: 'http://127.0.0.1:1', maxRetries: 0 })
      .attach();
    await missing.connect();
    await assert.rejects(
      missing.chat({ messages: [{ role: 'user', content: 'Hi' }] }),
      LlmUnavailableError,
    );
  });

  test('[llm-t269] reads LLM_QWEN_* with its region, never the keys of OpenAI', async () => {
    vi.stubEnv('OPENAI_BASE_URL', 'http://openai.local/v1');
    const llm = LlmQwen.create().configure(LLM_QWEN_CONFIG).attach();
    config.load({
      sources: [
        testTool.source({
          LLM_QWEN_API_KEY: 'sk-qwen',
          LLM_QWEN_REGION: 'china',
          LLM_QWEN_MODEL: 'qwen-max',
          LLM_OPENAI_API_KEY: 'sk-openai',
          OPENAI_BASE_URL: 'http://openai.local/v1',
        }),
      ],
    });
    testMatch.like(llm.$leyyo.options(), {
      apiKey: 'sk-qwen',
      region: 'china',
      model: 'qwen-max',
    });
    assert.equal(llm.$leyyo.options().baseUrl, undefined);
    await llm.connect();
    assert.equal(llm.native.apiKey, 'sk-qwen');
    assert.equal(llm.native.baseURL, 'https://dashscope.aliyuncs.com/compatible-mode/v1');
  });

  test('[llm-t270] reasoning is DashScope thinking with a budget; files and the Responses API are refused', async () => {
    const llm = LlmQwen.create('thinking')
      .configure({ model: 'qwen-plus', apiKey: 'none', baseUrl: url })
      .attach();
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: { effort: 'high' } });
    testMatch.like(bodies.at(-1), { enable_thinking: true, thinking_budget: 16384 });
    await llm.chat({
      messages: [{ role: 'user', content: 'Hi' }],
      reasoning: { budgetTokens: 2000 },
    });
    testMatch.like(bodies.at(-1), { enable_thinking: true, thinking_budget: 2000 });
    assert.equal(bodies.at(-1)?.['reasoning_effort'], undefined);
    await assert.rejects(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'file', mediaType: 'application/pdf', data: 'JVBE' }] },
        ],
      }),
      DeveloperError,
    );
    const responses = LlmQwen.create('responses')
      .configure({ model: 'qwen-plus', apiKey: 'none', baseUrl: url, api: 'responses' })
      .attach();
    await assert.rejects(responses.connect(), DeveloperError);
  });

  test('[llm-t271] recordings go as input_audio, inline as a data URL or by their address', async () => {
    const llm = LlmQwen.create('omni')
      .configure({ model: 'qwen-omni-turbo', apiKey: 'none', baseUrl: url })
      .attach();
    await llm.connect();
    assert.equal(llm.hasAudioUrls, true);
    await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' },
            { type: 'audio', mediaType: 'audio/mpeg', url: 'https://x.io/a.mp3' },
          ],
        },
      ],
    });
    testMatch.same((bodies.at(-1)?.['messages'] as unknown[])[0], {
      role: 'user',
      content: [
        { type: 'input_audio', input_audio: { data: 'data:;base64,UklGRg==', format: 'wav' } },
        { type: 'input_audio', input_audio: { data: 'https://x.io/a.mp3', format: 'mp3' } },
      ],
    });
    const computer = LlmQwen.create('computer')
      .configure({
        model: 'qwen-plus',
        apiKey: 'none',
        baseUrl: url,
        computerUse: { displayWidth: 800, displayHeight: 600, environment: 'browser' },
      })
      .attach();
    await assert.rejects(computer.connect(), DeveloperError);
  });
});

describe('sealed fields', () => {
  test('[llm-t272] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmQwenConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl', 'region']);
  });
});
