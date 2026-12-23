import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, envSource, registry, Sealed } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { llms } from '@leyyo/llm';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { testKit, type TestHttpServer } from '@leyyo/test';
import { LLM_COHERE_CONFIG, LlmCohere, LlmCohereConfig } from '@leyyo/llm-cohere';
import { vitestKit } from '@leyyo/test/vitest';

// Real runs wait for an account: LLM_COHERE_API_KEY (with _EMBEDDING_MODEL, _RERANK_MODEL).
const env = testTool.envOf('LLM_COHERE');

describe.skipIf(env['apiKey'] === undefined)('Cohere, real run (waits for an account)', () => {
  vitestKit.useRealRun({ package: '@leyyo/llm-cohere', target: 'Cohere API v2', kind: 'account' });
  test('[llm-t353] embeds and reranks on Cohere (waits for a Cohere account: LLM_COHERE_API_KEY)', async () => {
    const llm = LlmCohere.create('real')
      .configure({
        apiKey: env['apiKey'],
        embeddingModel: env['embeddingModel'] ?? 'embed-v4.0',
        rerankModel: env['rerankModel'] ?? 'rerank-v3.5',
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

describe('Cohere on a fake server', () => {
  let server: TestHttpServer;

  beforeAll(async () => {
    server = await testKit.httpServer((request) => {
      const body = request.body as {
        texts?: string[];
        documents?: string[];
        output_dimension?: number;
        top_n?: number;
      };
      if (request.path === '/v2/embed') {
        return {
          body: {
            id: 'e1',
            embeddings: { float: (body.texts ?? []).map((t) => [t.length]) },
            texts: body.texts,
            ...(body.output_dimension === undefined
              ? {}
              : { meta: { billed_units: { input_tokens: (body.texts ?? []).length * 2 } } }),
          },
        };
      }
      return {
        body: {
          id: 'r1',
          results: [...(body.documents ?? [])]
            .map((d, index) => ({ index, relevance_score: d.length / 10 }))
            .reverse(),
          ...(body.top_n === undefined
            ? {}
            : { meta: { billed_units: { search_units: 1 }, tokens: { input_tokens: 9 } } }),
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

  test('[llm-t354] embeds in requests of 96 texts with an input type and reranks with top_n on API v2', async () => {
    const llm = LlmCohere.create()
      .configure({
        apiKey: 'key-1',
        baseUrl: server.url,
        embeddingModel: 'embed-v4.0',
        rerankModel: 'rerank-v3.5',
      })
      .attach();
    await llm.connect();
    const before = server.requests.length;
    const inputs = Array.from({ length: 97 }, (_, index) => `t${String(index)}`);
    const embedded = await llm.embed({ inputs, dimensions: 256 });
    testMatch.like(embedded, { model: 'embed-v4.0', inputTokens: 194 });
    assert.equal(embedded.vectors.length, 97);
    testMatch.same(embedded.vectors[96], [3]);
    const sent = server.requests.slice(before);
    assert.equal(sent.length, 2);
    testMatch.like(sent[0], {
      path: '/v2/embed',
      headers: { authorization: 'Bearer key-1' },
      body: {
        model: 'embed-v4.0',
        input_type: 'search_document',
        embedding_types: ['float'],
        output_dimension: 256,
      },
    });
    const ranked = await llm.rerank({ query: 'bike', documents: ['a', 'abc', 'ab'], topN: 1 });
    testMatch.same(ranked, {
      model: 'rerank-v3.5',
      results: [{ index: 1, score: 0.3, document: 'abc' }],
      inputTokens: 9,
    });
    testMatch.like(server.requests.at(-1), {
      path: '/v2/rerank',
      body: { model: 'rerank-v3.5', query: 'bike', top_n: 1 },
    });
    // Without a top_n, a dimension or the meta of the answer.
    testMatch.like(await llm.embed({ inputs: ['a'] }), { vectors: [[1]], inputTokens: 0 });
    const all = await llm.rerank({ query: 'bike', documents: ['a', 'ab'] });
    testMatch.like(all, { results: [{ index: 1 }, { index: 0 }], inputTokens: 0 });
  });

  test('[llm-t355] reads LLM_COHERE_*, seals the connection fields and reports its address', async () => {
    vi.stubEnv('LLM_COHERE_API_KEY', 'key-env');
    vi.stubEnv('LLM_COHERE_BASE_URL', server.url);
    vi.stubEnv('LLM_COHERE_EMBEDDING_MODEL', 'embed-env');
    vi.stubEnv('LLM_COHERE_INPUT_TYPE', 'search_query');
    const llm = LlmCohere.create().configure(LLM_COHERE_CONFIG).attach();
    config.load({ sources: [envSource()] });
    await llm.connect();
    await llm.ping();
    testMatch.like(server.requests.at(-1), {
      path: '/v2/embed',
      headers: { authorization: 'Bearer key-env' },
      body: { model: 'embed-env', texts: ['ping'], input_type: 'search_query' },
    });
    const sealed = registry
      .decoratorsOf(LlmCohereConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl']);
    const accepted = llmTransportCheck({
      kind: 'cohere',
      attach: (name, address, insecure) =>
        LlmCohere.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
