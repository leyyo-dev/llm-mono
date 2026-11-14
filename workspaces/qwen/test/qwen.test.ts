import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, DeveloperError, envSource, registry, Sealed } from '@leyyo/core';
import { LlmUnavailableError, llms } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpRequest, type TestHttpServer } from '@leyyo/test';
import { LLM_QWEN_CONFIG, LlmQwen, LlmQwenConfig } from '@leyyo/llm-qwen';

/** The JSON body of a request of the fake provider; `{}` without one. */
const bodyOf = (request: TestHttpRequest | undefined): Record<string, unknown> =>
  (request?.body ?? {}) as Record<string, unknown>;

// Runs against Model Studio when LLM_QWEN_API_KEY is set (with LLM_QWEN_REGION for a key of
// mainland China); skipped otherwise.
const env = testTool.envOf('LLM_QWEN');

describe.skipIf(env['apiKey'] === undefined)('[2] the shared suite on Qwen', () => {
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

describe('[3.1] Qwen', () => {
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

  it('[3.1.1] sends max_tokens and asks for a JSON object with the schema in the system prompt', async () => {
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
    expect(response.output).toEqual({ city: 'Paris' });
    expect(response.usage).toEqual({ inputTokens: 5, outputTokens: 3 });
    const body = bodies.at(-1);
    expect(body).toMatchObject({ model: 'qwen-plus', max_tokens: 20 });
    expect(body?.['response_format']).toEqual({ type: 'json_object' });
    const messages = body?.['messages'] as { role: string; content: string }[];
    expect(messages[0]?.role).toBe('system');
    expect(messages[0]?.content).toMatch(/^Be exact\.\n\nAnswer only with a JSON object/);
    expect(messages[0]?.content).toContain('"city"');
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    expect(bodies.at(-1)?.['response_format']).toBeUndefined();
    expect(llm.tech).toBe('qwen');
  });

  it('[3.1.2] the region picks the address; a server that cannot be reached is unavailable', async () => {
    const china = LlmQwen.create('china')
      .configure({ model: 'qwen-plus', apiKey: 'x', region: 'china' })
      .attach();
    await china.connect();
    expect(china.native.baseURL).toBe('https://dashscope.aliyuncs.com/compatible-mode/v1');
    const missing = LlmQwen.create('missing')
      .configure({ model: 'qwen-plus', apiKey: 'x' })
      .native({ baseURL: 'http://127.0.0.1:1', maxRetries: 0 })
      .attach();
    await missing.connect();
    await expect(missing.chat({ messages: [{ role: 'user', content: 'Hi' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });

  it('[3.1.3] reads LLM_QWEN_* with its region, never the keys of OpenAI', async () => {
    vi.stubEnv('LLM_QWEN_API_KEY', 'sk-qwen');
    vi.stubEnv('LLM_QWEN_REGION', 'china');
    vi.stubEnv('LLM_QWEN_MODEL', 'qwen-max');
    vi.stubEnv('LLM_OPENAI_API_KEY', 'sk-openai');
    vi.stubEnv('OPENAI_BASE_URL', 'http://openai.local/v1');
    const llm = LlmQwen.create().configure(LLM_QWEN_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(llm.$leyyo.options()).toMatchObject({
      apiKey: 'sk-qwen',
      region: 'china',
      model: 'qwen-max',
    });
    expect(llm.$leyyo.options().baseUrl).toBeUndefined();
    await llm.connect();
    expect(llm.native.apiKey).toBe('sk-qwen');
    expect(llm.native.baseURL).toBe('https://dashscope.aliyuncs.com/compatible-mode/v1');
  });

  it('[3.1.4] reasoning is DashScope thinking with a budget; files and the Responses API are refused', async () => {
    const llm = LlmQwen.create('thinking')
      .configure({ model: 'qwen-plus', apiKey: 'none', baseUrl: url })
      .attach();
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }], reasoning: { effort: 'high' } });
    expect(bodies.at(-1)).toMatchObject({ enable_thinking: true, thinking_budget: 16384 });
    await llm.chat({
      messages: [{ role: 'user', content: 'Hi' }],
      reasoning: { budgetTokens: 2000 },
    });
    expect(bodies.at(-1)).toMatchObject({ enable_thinking: true, thinking_budget: 2000 });
    expect(bodies.at(-1)?.['reasoning_effort']).toBeUndefined();
    await expect(
      llm.chat({
        messages: [
          { role: 'user', content: [{ type: 'file', mediaType: 'application/pdf', data: 'JVBE' }] },
        ],
      }),
    ).rejects.toThrow(DeveloperError);
    const responses = LlmQwen.create('responses')
      .configure({ model: 'qwen-plus', apiKey: 'none', baseUrl: url, api: 'responses' })
      .attach();
    await expect(responses.connect()).rejects.toThrow(DeveloperError);
  });

  it('[3.1.5] recordings go as input_audio, inline as a data URL or by their address', async () => {
    const llm = LlmQwen.create('omni')
      .configure({ model: 'qwen-omni-turbo', apiKey: 'none', baseUrl: url })
      .attach();
    await llm.connect();
    expect(llm.hasAudioUrls).toBe(true);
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
    expect((bodies.at(-1)?.['messages'] as unknown[])[0]).toEqual({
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
    await expect(computer.connect()).rejects.toThrow(DeveloperError);
  });
});

describe('[3.2] sealed fields', () => {
  it('[3.2.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmQwenConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    expect(sealed).toEqual(['apiKey', 'baseUrl', 'region']);
  });
});
