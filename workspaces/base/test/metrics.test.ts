import { afterEach, describe, expect, it } from 'vitest';
import { config } from '@leyyo/core';
import { MetricsService } from '@leyyo/app-infra';
import { llmMetrics, llms } from '@leyyo/llm';
import { FakeLibraryError, FakeLlm } from './fake.ts';

afterEach(() => {
  llmMetrics.$testReset();
  llms.$testReset();
  config.$testReset();
});

describe('[7.1] metrics', () => {
  it('[7.1.1] operations are counted by result and timed, tokens counted by model', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const service = new MetricsService();
    llmMetrics.attach(service);
    llmMetrics.attach(service);
    const llm = FakeLlm.create('main')
      .configure({ model: 'fake-1', embeddingModel: 'fake-e' })
      .attach();
    await llm.connect();
    await llm.ping();
    await llm.chat({ messages: [{ role: 'user', content: 'secret prompt' }] });
    llm.native.next = new FakeLibraryError('quota', 'too many');
    await expect(llm.chat({ messages: [{ role: 'user', content: 'Hi' }] })).rejects.toThrow();
    const chunks: unknown[] = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    expect(chunks).toHaveLength(2);
    await llm.embed({ inputs: ['a', 'b'] });
    const text = await service.render();
    for (const op of ['connect', 'ping', 'chat', 'stream', 'embed']) {
      expect(text).toContain(`llm_operations_total{connection="main",op="${op}",result="ok"} 1`);
    }
    expect(text).toContain('llm_operations_total{connection="main",op="chat",result="error"} 1');
    expect(text).toContain('llm_operation_duration_seconds_count{connection="main",op="chat"} 2');
    expect(text).toContain('llm_tokens_total{connection="main",model="fake-1",kind="input"} 6');
    expect(text).toContain('llm_tokens_total{connection="main",model="fake-1",kind="output"} 2');
    expect(text).toContain('llm_tokens_total{connection="main",model="fake-e",kind="input"} 2');
    // Never a prompt or an answer (inf.4.3).
    expect(text).not.toContain('secret');
    await llm.close();
  });

  it('[7.1.2] nothing is measured before the metrics are attached', async () => {
    const llm = FakeLlm.create('quiet').configure({}).attach();
    await llm.connect();
    await llm.ping();
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const service = new MetricsService();
    llmMetrics.attach(service);
    expect(await service.render()).not.toContain('connection="quiet"');
    await llm.close();
  });

  it('[7.1.3] the cost of a priced model is counted by the model that answered', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const service = new MetricsService();
    llmMetrics.attach(service);
    const llm = FakeLlm.create('priced')
      .configure({ model: 'fake-1', prices: { 'fake-1': { input: 1_000_000, output: 2_000_000 } } })
      .attach();
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    await llm.chat({ model: 'free', messages: [{ role: 'user', content: 'Hi' }] });
    const text = await service.render();
    expect(text).toContain('llm_cost_total{connection="priced",model="fake-1"} 5');
    expect(text).not.toContain('model="free"} ');
    await llm.close();
  });
});
