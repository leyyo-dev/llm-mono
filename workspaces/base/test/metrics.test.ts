import { afterEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { config } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { MetricsService } from '@leyyo/app-infra';
import { llmMetrics, llms } from '@leyyo/llm';
import { fakeLibraryError, FakeLlm } from './fake.ts';

afterEach(() => {
  llmMetrics.$testReset();
  llms.$testReset();
  config.$testReset();
});

describe('[7.1] metrics', () => {
  test('[7.1.1] operations are counted by result and timed, tokens counted by model', async () => {
    config.load({ sources: [testTool.source()] });
    const service = new MetricsService();
    llmMetrics.attach(service);
    llmMetrics.attach(service);
    const llm = FakeLlm.create('main')
      .configure({ model: 'fake-1', embeddingModel: 'fake-e' })
      .attach();
    await llm.connect();
    await llm.ping();
    await llm.chat({ messages: [{ role: 'user', content: 'secret prompt' }] });
    llm.native.next = fakeLibraryError('quota', 'too many');
    await assert.rejects(llm.chat({ messages: [{ role: 'user', content: 'Hi' }] }));
    const chunks: unknown[] = [];
    for await (const chunk of llm.stream({ messages: [{ role: 'user', content: 'Hi' }] })) {
      chunks.push(chunk);
    }
    assert.equal(chunks.length, 2);
    await llm.embed({ inputs: ['a', 'b'] });
    const text = await service.render();
    for (const op of ['connect', 'ping', 'chat', 'stream', 'embed']) {
      assert.ok(text.includes(`llm_operations_total{connection="main",op="${op}",result="ok"} 1`));
    }
    assert.ok(text.includes('llm_operations_total{connection="main",op="chat",result="error"} 1'));
    assert.ok(text.includes('llm_operation_duration_seconds_count{connection="main",op="chat"} 2'));
    assert.ok(text.includes('llm_tokens_total{connection="main",model="fake-1",kind="input"} 6'));
    assert.ok(text.includes('llm_tokens_total{connection="main",model="fake-1",kind="output"} 2'));
    assert.ok(text.includes('llm_tokens_total{connection="main",model="fake-e",kind="input"} 2'));
    // Never a prompt or an answer (inf.4.3).
    assert.ok(!text.includes('secret'));
    await llm.close();
  });

  test('[7.1.3] the cost of a priced model is counted by the model that answered', async () => {
    config.load({ sources: [testTool.source()] });
    const service = new MetricsService();
    llmMetrics.attach(service);
    const llm = FakeLlm.create('priced')
      .configure({ model: 'fake-1', prices: { 'fake-1': { input: 1_000_000, output: 2_000_000 } } })
      .attach();
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    await llm.chat({ model: 'free', messages: [{ role: 'user', content: 'Hi' }] });
    const text = await service.render();
    assert.ok(text.includes('llm_cost_total{connection="priced",model="fake-1"} 5'));
    assert.ok(!text.includes('model="free"} '));
    await llm.close();
  });
});
