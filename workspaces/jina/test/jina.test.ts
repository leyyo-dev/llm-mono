import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, envSource, registry, Sealed } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { llms } from '@leyyo/llm';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { testKit, type TestHttpServer } from '@leyyo/test';
import { LLM_JINA_CONFIG, LlmJina, LlmJinaConfig } from '@leyyo/llm-jina';
import { vitestKit } from '@leyyo/test/vitest';

// Real runs wait for an account: LLM_JINA_API_KEY (with _EMBEDDING_MODEL, _RERANK_MODEL).
const env = testTool.envOf('LLM_JINA');

describe.skipIf(env['apiKey'] === undefined)('Jina, real run (waits for an account)', () => {
  vitestKit.useRealRun({ package: '@leyyo/llm-jina', target: 'Jina AI API v1', kind: 'account' });
  test('[llm-t347] embeds and reranks on Jina (waits for a Jina account: LLM_JINA_API_KEY)', async () => {
    const llm = LlmJina.create('real')
      .configure({
        apiKey: env['apiKey'],
        embeddingModel: env['embeddingModel'] ?? 'jina-embeddings-v3',
        rerankModel: env['rerankModel'] ?? 'jina-reranker-v2-base-multilingual',
      })
      .attach();
    try {
      await llm.connect();
      const embedded = await llm.embed({ inputs: ['a red bike', 'a blue car'] });
      assert.equal(embedded.vectors.length, 2);
      const ranked = await llm.rerank({
        query: 'bicycle',
        documents: ['a blue car', 'a red bike'],
      });
      assert.equal(ranked.results[0]?.document, 'a red bike');
    } finally {
      llms.$testReset();
    }
  });
});

describe('Jina on a fake server', () => {
  let server: TestHttpServer;

  beforeAll(async () => {
    server = await testKit.httpServer((request) => {
      const body = request.body as {
        input?: string[];
        documents?: string[];
        model: string;
        dimensions?: number;
        task?: string;
        top_n?: number;
      };
      if (request.path === '/v1/embeddings') {
        return {
          body: {
            model: body.model,
            object: 'list',
            data: (body.input ?? []).map((t, index) => ({ index, embedding: [t.length] })),
            ...(body.dimensions !== undefined
              ? { usage: { total_tokens: 99, prompt_tokens: (body.input ?? []).length } }
              : body.task !== undefined
                ? { usage: { total_tokens: 7 } }
                : {}),
          },
        };
      }
      return {
        body: {
          model: body.model,
          results: (body.documents ?? []).map((d, index) => ({
            index,
            relevance_score: d.length / 10,
          })),
          ...(body.top_n === undefined ? {} : { usage: { total_tokens: 5 } }),
        },
      };
    });
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
  });

  test('[llm-t348] embeds with a task and dimensions and reranks without asking the documents back', async () => {
    const llm = LlmJina.create()
      .configure({
        apiKey: 'key-1',
        baseUrl: `${server.url}/v1`,
        embeddingModel: 'jina-embeddings-v3',
        rerankModel: 'jina-reranker-v2-base-multilingual',
        task: 'retrieval.passage',
      })
      .attach();
    await llm.connect();
    const embedded = await llm.embed({ inputs: ['a', 'bb'], dimensions: 64 });
    testMatch.same(embedded, {
      model: 'jina-embeddings-v3',
      vectors: [[1], [2]],
      inputTokens: 2,
    });
    testMatch.like(server.requests.at(-1), {
      path: '/v1/embeddings',
      headers: { authorization: 'Bearer key-1' },
      body: { input: ['a', 'bb'], task: 'retrieval.passage', dimensions: 64 },
    });
    const ranked = await llm.rerank({ query: 'bike', documents: ['a', 'abc'], topN: 5 });
    testMatch.same(
      ranked.results.map((r) => r.document),
      ['abc', 'a'],
    );
    assert.equal(ranked.inputTokens, 5);
    testMatch.like(server.requests.at(-1), {
      path: '/v1/rerank',
      body: { query: 'bike', return_documents: false, top_n: 5 },
    });
    // Without a top_n, a dimension, a task or the usage of the answer.
    assert.equal((await llm.embed({ inputs: ['a'] })).inputTokens, 7);
    assert.equal((await llm.rerank({ query: 'bike', documents: ['a'] })).inputTokens, 0);
    const plain = LlmJina.create('plain')
      .configure({ baseUrl: `${server.url}/v1`, embeddingModel: 'e' })
      .attach();
    await plain.connect();
    assert.equal((await plain.embed({ inputs: ['a'] })).inputTokens, 0);
    assert.equal(server.requests.at(-1)?.headers.authorization, undefined);
  });

  test('[llm-t356] reads LLM_JINA_*, seals the connection fields and reports its address', async () => {
    vi.stubEnv('LLM_JINA_API_KEY', 'key-env');
    vi.stubEnv('LLM_JINA_BASE_URL', `${server.url}/v1`);
    vi.stubEnv('LLM_JINA_RERANK_MODEL', 'rerank-env');
    vi.stubEnv('LLM_JINA_TASK', 'retrieval.query');
    const llm = LlmJina.create().configure(LLM_JINA_CONFIG).attach();
    config.load({ sources: [envSource()] });
    testMatch.like(llm.$leyyo.options(), { apiKey: 'key-env', task: 'retrieval.query' });
    await llm.connect();
    await llm.ping();
    testMatch.like(server.requests.at(-1), {
      path: '/v1/rerank',
      headers: { authorization: 'Bearer key-env' },
      body: { model: 'rerank-env', documents: ['ping'] },
    });
    const sealed = registry
      .decoratorsOf(LlmJinaConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl']);
    const accepted = llmTransportCheck({
      kind: 'jina',
      attach: (name, address, insecure) =>
        LlmJina.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
