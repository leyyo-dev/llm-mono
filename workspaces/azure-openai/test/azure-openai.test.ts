import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import { config, envSource } from '@leyyo/core';
import { LlmProviderError, llms } from '@leyyo/llm';
import { llmEnvOf, llmSuite } from '@leyyo/llm/testing';
import { LLM_AZURE_OPENAI_CONFIG, LlmAzureOpenai } from '@leyyo/llm-azure-openai';
import { LlmOpenai, openai } from '@leyyo/llm-openai';

// Runs against an Azure OpenAI resource when LLM_AZURE_OPENAI_ENDPOINT and _API_KEY are set, with
// LLM_AZURE_OPENAI_API_VERSION and the deployments in _MODEL and _EMBEDDING_MODEL; skipped
// otherwise.
const env = llmEnvOf('LLM_AZURE_OPENAI');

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
  let server: Server;
  let url = '';

  beforeAll(async () => {
    server = createServer((request, response) => {
      requests.push({
        url: request.url ?? '',
        apiKey: request.headers['api-key'] as string | undefined,
      });
      request.resume();
      request.on('end', () => {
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
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    url = `http://127.0.0.1:${String((server.address() as AddressInfo).port)}`;
  });

  afterAll(async () => {
    await new Promise((resolve) => server.close(resolve));
  });

  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
  });

  it('[3.1.1] a model runs on the AzureOpenAI client of the OpenAI driver', async () => {
    const llm = LlmAzureOpenai.create('azure')
      .configure({
        model: 'gpt-5-mini',
        endpoint: 'http://127.0.0.1:1',
        apiKey: 'none',
        apiVersion: '2025-04-01-preview',
      })
      .attach();
    await llm.connect();
    expect(llm.native).toBeInstanceOf(openai.AzureOpenAI);
    expect(llm).toBeInstanceOf(LlmOpenai);
    expect(llm.tech).toBe('azure-openai');
    expect(llms.get(LlmAzureOpenai, 'azure')).toBe(llm);
  });

  it('[3.1.2] sends the API version, the key and the deployment of the model', async () => {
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
    expect(response.text).toBe('pong');
    expect(requests.at(-1)).toEqual({
      url: '/openai/deployments/chat-deployment/chat/completions?api-version=2025-01-01',
      apiKey: 'key',
    });
  });

  it('[3.1.3] reads LLM_AZURE_OPENAI_* and the keys of the AzureOpenAI client', async () => {
    vi.stubEnv('AZURE_OPENAI_ENDPOINT', url);
    vi.stubEnv('OPENAI_API_VERSION', '2025-04-01-preview');
    vi.stubEnv('LLM_AZURE_OPENAI_API_KEY', 'key-azure');
    vi.stubEnv('LLM_AZURE_OPENAI_DEPLOYMENT', 'gpt-deployment');
    vi.stubEnv('LLM_OPENAI_API_KEY', 'key-openai');
    const llm = LlmAzureOpenai.create().configure(LLM_AZURE_OPENAI_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(llm.$leyyo.options()).toMatchObject({
      endpoint: url,
      apiVersion: '2025-04-01-preview',
      apiKey: 'key-azure',
      deployment: 'gpt-deployment',
    });
    await llm.connect();
    expect(llm.native.apiKey).toBe('key-azure');
    expect(llm.native.baseURL).toBe(`${url}/openai`);
    await llm.chat({ model: 'other', messages: [{ role: 'user', content: 'ping' }] });
    expect(requests.at(-1)?.url).toBe(
      '/openai/deployments/gpt-deployment/chat/completions?api-version=2025-04-01-preview',
    );
  });

  it('[3.1.4] the client never reads the API version or the key itself', async () => {
    vi.stubEnv('OPENAI_API_VERSION', '2025-04-01-preview');
    vi.stubEnv('AZURE_OPENAI_API_KEY', 'key-env');
    const noVersion = LlmAzureOpenai.create('no-version')
      .configure({ model: 'm', endpoint: url, apiKey: 'key' })
      .attach();
    await expect(noVersion.connect()).rejects.toThrow(LlmProviderError);
    const noKey = LlmAzureOpenai.create('no-key')
      .configure({ model: 'm', endpoint: url, apiVersion: '2025-01-01' })
      .attach();
    await expect(noKey.connect()).rejects.toThrow(LlmProviderError);
  });

  it('[3.1.5] reads LLM_AZURE_OPENAI_API and _MAX_RETRIES; maxRetries reaches the client', async () => {
    vi.stubEnv('LLM_AZURE_OPENAI_ENDPOINT', url);
    vi.stubEnv('LLM_AZURE_OPENAI_API_VERSION', '2025-04-01-preview');
    vi.stubEnv('LLM_AZURE_OPENAI_API_KEY', 'key-azure');
    vi.stubEnv('LLM_AZURE_OPENAI_API', 'responses');
    vi.stubEnv('LLM_AZURE_OPENAI_MAX_RETRIES', '1');
    const llm = LlmAzureOpenai.create().configure(LLM_AZURE_OPENAI_CONFIG).attach();
    config.load({ sources: [envSource()] });
    expect(llm.$leyyo.options()).toMatchObject({ api: 'responses', maxRetries: 1 });
    await llm.connect();
    expect(llm.native.maxRetries).toBe(1);
    expect(llm.hasFileUrls).toBe(true);
  });
});
