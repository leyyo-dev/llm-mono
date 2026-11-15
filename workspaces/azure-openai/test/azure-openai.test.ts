import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, envSource, registry, Sealed } from '@leyyo/core';
import { LlmProviderError, llms } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { testMatch, testTool } from '@leyyo/core/testing';
import { testKit, type TestHttpServer } from '@leyyo/test';
import {
  LLM_AZURE_OPENAI_CONFIG,
  LlmAzureOpenai,
  LlmAzureOpenaiConfig,
} from '@leyyo/llm-azure-openai';
import { LlmOpenai, openai } from '@leyyo/llm-openai';

// Runs against an Azure OpenAI resource when LLM_AZURE_OPENAI_ENDPOINT and _API_KEY are set, with
// LLM_AZURE_OPENAI_API_VERSION and the deployments in _MODEL and _EMBEDDING_MODEL; skipped
// otherwise.
const env = testTool.envOf('LLM_AZURE_OPENAI');

describe.skipIf(env['endpoint'] === undefined || env['apiKey'] === undefined)(
  '[2] the shared suite on Azure OpenAI',
  () => {
    llmSuite(2, {
      attach: (name) =>
        LlmAzureOpenai.create(name)
          .configure({
            endpoint: env['endpoint'],
            apiKey: env['apiKey'],
            apiVersion: env['apiVersion'] ?? '2025-04-01-preview',
            model: env['model'] ?? 'gpt-5-mini',
            embeddingModel: env['embeddingModel'] ?? 'text-embedding-3-small',
          })
          .attach(),
    });
  },
);

describe('[3.1] Azure OpenAI', () => {
  const requests: { url: string; apiKey: string | undefined }[] = [];
  let server: TestHttpServer;
  let url = '';

  beforeAll(async () => {
    server = await testKit.httpServer((request, response) => {
      requests.push({
        url: request.url,
        apiKey: request.headers['api-key'] as string | undefined,
      });
      response.setHeader('content-type', 'application/json');
      response.end(
        JSON.stringify({
          id: 'x',
          object: 'chat.completion',
          created: 0,
          model: 'gpt-5-mini',
          choices: [
            { index: 0, message: { role: 'assistant', content: 'pong' }, finish_reason: 'stop' },
          ],
          usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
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

  test('[3.1.1] a model runs on the AzureOpenAI client of the OpenAI driver', async () => {
    const llm = LlmAzureOpenai.create('azure')
      .configure({
        model: 'gpt-5-mini',
        endpoint: 'http://127.0.0.1:1',
        apiKey: 'none',
        apiVersion: '2025-04-01-preview',
      })
      .attach();
    await llm.connect();
    assert.ok(llm.native instanceof openai.AzureOpenAI);
    assert.ok(llm instanceof LlmOpenai);
    assert.equal(llm.tech, 'azure-openai');
    assert.equal(llms.get(LlmAzureOpenai, 'azure'), llm);
  });

  test('[3.1.2] sends the API version, the key and the deployment of the model', async () => {
    const llm = LlmAzureOpenai.create()
      .configure({
        model: 'chat-deployment',
        endpoint: url,
        apiKey: 'key',
        apiVersion: '2025-01-01',
      })
      .native({ maxRetries: 0 })
      .attach();
    await llm.connect();
    const response = await llm.chat({ messages: [{ role: 'user', content: 'ping' }] });
    assert.equal(response.text, 'pong');
    testMatch.same(requests.at(-1), {
      url: '/openai/deployments/chat-deployment/chat/completions?api-version=2025-01-01',
      apiKey: 'key',
    });
  });

  test('[3.1.3] reads LLM_AZURE_OPENAI_* and the keys of the AzureOpenAI client', async () => {
    vi.stubEnv('AZURE_OPENAI_ENDPOINT', url);
    vi.stubEnv('OPENAI_API_VERSION', '2025-04-01-preview');
    vi.stubEnv('LLM_AZURE_OPENAI_API_KEY', 'key-azure');
    vi.stubEnv('LLM_AZURE_OPENAI_DEPLOYMENT', 'gpt-deployment');
    vi.stubEnv('LLM_OPENAI_API_KEY', 'key-openai');
    const llm = LlmAzureOpenai.create().configure(LLM_AZURE_OPENAI_CONFIG).attach();
    config.load({ sources: [envSource()] });
    testMatch.like(llm.$leyyo.options(), {
      endpoint: url,
      apiVersion: '2025-04-01-preview',
      apiKey: 'key-azure',
      deployment: 'gpt-deployment',
    });
    await llm.connect();
    assert.equal(llm.native.apiKey, 'key-azure');
    assert.equal(llm.native.baseURL, `${url}/openai`);
    await llm.chat({ model: 'other', messages: [{ role: 'user', content: 'ping' }] });
    assert.equal(
      requests.at(-1)?.url,
      '/openai/deployments/gpt-deployment/chat/completions?api-version=2025-04-01-preview',
    );
  });

  test('[3.1.4] the client never reads the API version or the key itself', async () => {
    vi.stubEnv('OPENAI_API_VERSION', '2025-04-01-preview');
    vi.stubEnv('AZURE_OPENAI_API_KEY', 'key-env');
    const noVersion = LlmAzureOpenai.create('no-version')
      .configure({ model: 'm', endpoint: url, apiKey: 'key' })
      .attach();
    await assert.rejects(noVersion.connect(), LlmProviderError);
    const noKey = LlmAzureOpenai.create('no-key')
      .configure({ model: 'm', endpoint: url, apiVersion: '2025-01-01' })
      .attach();
    await assert.rejects(noKey.connect(), LlmProviderError);
  });

  test('[3.1.5] reads LLM_AZURE_OPENAI_API and _MAX_RETRIES; maxRetries reaches the client', async () => {
    vi.stubEnv('LLM_AZURE_OPENAI_ENDPOINT', url);
    vi.stubEnv('LLM_AZURE_OPENAI_API_VERSION', '2025-04-01-preview');
    vi.stubEnv('LLM_AZURE_OPENAI_API_KEY', 'key-azure');
    vi.stubEnv('LLM_AZURE_OPENAI_API', 'responses');
    vi.stubEnv('LLM_AZURE_OPENAI_MAX_RETRIES', '1');
    const llm = LlmAzureOpenai.create().configure(LLM_AZURE_OPENAI_CONFIG).attach();
    config.load({ sources: [envSource()] });
    testMatch.like(llm.$leyyo.options(), { api: 'responses', maxRetries: 1 });
    await llm.connect();
    assert.equal(llm.native.maxRetries, 1);
    assert.equal(llm.hasFileUrls, true);
  });
});

describe('[3.2] sealed fields', () => {
  test('[3.2.1] the connection fields are sealed, so a change while running never touches them; tuning fields stay open', () => {
    const sealed = registry
      .decoratorsOf(LlmAzureOpenaiConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['api', 'apiKey', 'apiVersion', 'baseUrl', 'deployment', 'endpoint']);
  });
});
