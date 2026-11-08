import { afterEach, describe, expect, it } from 'vitest';
import { config } from '@leyyo/core';
import '@leyyo/app-infra';
import { health } from '@leyyo/app-infra';
import { LlmHost, LlmUnavailableError, llmMetrics, llms } from '@leyyo/llm';
import { FakeLlm } from './fake.ts';

afterEach(() => {
  llms.$testReset();
  llmMetrics.$testReset();
  health.$testReset();
  config.$testReset();
});

describe('[5.1] health checks', () => {
  it('[5.1.1] every connection gets a non-critical check once @leyyo/app-infra is loaded', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const main = FakeLlm.create('main').configure({}).attach();
    const host = new LlmHost();
    await host.connect();
    expect((await health.check()).components['llm-main']).toMatchObject({
      status: 'UP',
      critical: false,
    });
    expect(main.native.calls).toContain('check');
    await host.close();
  });

  it('[5.1.2] ping fails on a closed model', async () => {
    const llm = FakeLlm.create('closed').configure({}).attach();
    await expect(llm.ping()).rejects.toThrow(LlmUnavailableError);
  });
});
