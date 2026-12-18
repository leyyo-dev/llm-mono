import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { testMatch, testTool } from '@leyyo/core/testing';
import { llmMetrics, LlmProviderError, llms, type LlmRerankRequest } from '@leyyo/llm';
import { FakeLlm } from './fake.ts';

afterEach(() => {
  llms.$testReset();
  vi.restoreAllMocks();
});

/** An open fake model that reranks on `rr-1` and makes no chat when `hasChat` is false. */
async function reranker(name?: string, hasChat = true): Promise<FakeLlm> {
  const llm = FakeLlm.create(name)
    .configure({ rerankModel: 'rr-1', hasRerank: true, hasChat })
    .attach();
  await llm.connect();
  return llm;
}

describe('rerank', () => {
  test('[llm-t343] ranks the documents best first with their texts, cuts them to topN and counts the tokens', async () => {
    const llm = await reranker();
    assert.equal(llm.hasRerank, true);
    assert.equal(llm.rerankModel, 'rr-1');
    const counted = vi.spyOn(llmMetrics, 'counted');
    llm.native.ranks = [
      { index: 2, score: 0.1 },
      { index: 0, score: 0.9 },
      { index: 1, score: 0.9 },
    ];
    const response = await llm.rerank({ query: 'bikes', documents: ['a', 'b', 'c'], topN: 2 });
    testMatch.same(response, {
      model: 'rr-1',
      results: [
        { index: 0, score: 0.9, document: 'a' },
        { index: 1, score: 0.9, document: 'b' },
      ],
      inputTokens: 7,
    });
    testMatch.same(llm.native.calls, ['rerank rr-1']);
    testMatch.like(llm.native.rerankings?.[0], { model: 'rr-1', query: 'bikes', topN: 2 });
    assert.ok(counted.mock.calls.some((c) => c[1] === 'rr-1' && c[2] === 'input' && c[3] === 7));
    const all = await llm.rerank({ model: 'rr-2', query: 'q', documents: ['xx', 'x'] });
    testMatch.same(
      all.results.map((r) => r.index),
      [0, 1],
    );
    assert.equal(all.model, 'rr-2');
  });

  test('[llm-t344] checks the request, the model and whether the provider reranks', async () => {
    const llm = await reranker();
    const invalid = (request: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(llm.rerank(request as LlmRerankRequest));
    assert.equal(await invalid({ query: '', documents: ['a'] }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ query: 'q', documents: [] }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ query: 'q', documents: ['a', ''] }), 'leyyo.llm.invalid-request');
    assert.equal(
      await invalid({ query: 'q', documents: ['a'], topN: 0 }),
      'leyyo.llm.invalid-request',
    );
    const unnamed = FakeLlm.create('none').configure({ hasRerank: true }).attach();
    const noModel = await testTool.rejectionOf(unnamed.rerank({ query: 'q', documents: ['a'] }));
    testMatch.like(noModel, { code: 'leyyo.llm.no-model' });
    assert.match(String((noModel as { params?: { fix?: unknown } }).params?.fix), /RERANK_MODEL/);
    const without = FakeLlm.create('without').configure({ rerankModel: 'rr' }).attach();
    assert.equal(without.hasRerank, false);
    assert.equal(
      await testTool.rejectionCodeOf(without.rerank({ query: 'q', documents: ['a'] })),
      'leyyo.llm.no-rerank',
    );
  });

  test('[llm-t345] a result of a document the request did not have is LlmProviderError', async () => {
    const llm = await reranker();
    llm.native.ranks = [{ index: 3, score: 1 }];
    await assert.rejects(llm.rerank({ query: 'q', documents: ['a'] }), LlmProviderError);
  });

  test('[llm-t346] a provider that does not chat refuses chat, stream and run', async () => {
    const llm = await reranker('ranker', false);
    assert.equal(llm.hasChat, false);
    const hello = { messages: [{ role: 'user', content: 'Hi' }] } as const;
    assert.equal(await testTool.rejectionCodeOf(llm.chat(hello)), 'leyyo.llm.no-chat');
    assert.equal(
      await testTool.rejectionCodeOf(llm.run({ ...hello, tools: [] })),
      'leyyo.llm.no-chat',
    );
    assert.equal(await testTool.rejectionCodeOf(llm.stream(hello).next()), 'leyyo.llm.no-chat');
    testMatch.same(llm.native.calls, []);
  });
});
