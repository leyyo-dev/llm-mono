import { afterEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, testResets } from '@leyyo/core';
import { testTool, type RecordingInfra } from '@leyyo/core/testing';
import { llmMetrics, llms } from '@leyyo/llm';
import { fakeLibraryError, FakeLlm, textReply } from './fake.ts';

afterEach(async () => {
  llmMetrics.$testReset();
  llms.$testReset();
  config.$testReset();
  // Unplugs the recorder of the core contracts (healthChecks, metricFactory, drainNeeds).
  await testResets.$testRun();
});

/**
 * The measurements of the recorder as lines of the Prometheus text format, `name{labels} value`;
 * a histogram counts its observations as `name_count`.
 */
function render(infra: RecordingInfra): string {
  const values = new Map<string, number>();
  for (const metric of infra.metrics.values()) {
    const name = metric.kind === 'histogram' ? `${metric.spec.name}_count` : metric.spec.name;
    for (const call of metric.calls) {
      const text = Object.entries(call.labels)
        .map(([k, v]) => `${k}="${v}"`)
        .join(',');
      const key = `${name}{${text}}`;
      values.set(key, (values.get(key) ?? 0) + (call.op === 'observe' ? 1 : call.value));
    }
  }
  return [...values].map(([key, value]) => `${key} ${String(value)}`).join('\n');
}

describe('metrics', () => {
  test('[llm-t98] operations are counted by result and timed, tokens counted by model', async () => {
    config.load({ sources: [testTool.source()] });
    const infra = testTool.infra();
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
    const text = render(infra);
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

  test('[llm-t99] the cost of a priced model is counted by the model that answered', async () => {
    config.load({ sources: [testTool.source()] });
    const infra = testTool.infra();
    const llm = FakeLlm.create('priced')
      .configure({ model: 'fake-1', prices: { 'fake-1': { input: 1_000_000, output: 2_000_000 } } })
      .attach();
    await llm.connect();
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    await llm.chat({ model: 'free', messages: [{ role: 'user', content: 'Hi' }] });
    const text = render(infra);
    assert.ok(text.includes('llm_cost_total{connection="priced",model="fake-1"} 5'));
    assert.ok(!text.includes('model="free"} '));
    await llm.close();
  });

  test('[llm-t307] the labels never hold a prompt, an answer or a tool argument', async () => {
    config.load({ sources: [testTool.source()] });
    const infra = testTool.infra();
    const llm = FakeLlm.create('main').configure({ model: 'fake-1' }).attach();
    await llm.connect();
    llm.native.replies.push(
      {
        model: 'fake-1',
        content: [
          { type: 'tool-call', id: 'c0', name: 'find', input: { query: 'secret-argument' } },
        ],
        finish: 'tool-calls',
        usage: { inputTokens: 1, outputTokens: 1 },
      },
      textReply('secret-answer'),
    );
    const result = await llm.run({
      messages: [{ role: 'user', content: 'secret-prompt' }],
      tools: [{ name: 'find', description: 'Finds', execute: () => 'secret-result' }],
    });
    assert.equal(result.response.text, 'secret-answer');
    const values = [...infra.metrics.values()].flatMap((m) =>
      m.calls.flatMap((c) => Object.values(c.labels).map(String)),
    );
    assert.ok(values.length > 0);
    assert.deepEqual(
      values.filter((v) => v.includes('secret')),
      [],
    );
    await llm.close();
  });
});
