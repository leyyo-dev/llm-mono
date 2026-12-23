import { afterAll, afterEach, beforeAll, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, envSource, registry, Sealed } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import {
  LlmAuthenticationError,
  LlmHttpStatusError,
  LlmProviderError,
  LlmQuotaError,
  LlmUnavailableError,
  llms,
} from '@leyyo/llm';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { testKit, type TestHttpReply, type TestHttpServer } from '@leyyo/test';
import { LLM_VOYAGE_CONFIG, LlmVoyage, LlmVoyageConfig } from '@leyyo/llm-voyage';
import { vitestKit } from '@leyyo/test/vitest';

// Real runs wait for an account: LLM_VOYAGE_API_KEY (with _EMBEDDING_MODEL, _RERANK_MODEL).
const env = testTool.envOf('LLM_VOYAGE');

describe.skipIf(env['apiKey'] === undefined)('Voyage, real run (waits for an account)', () => {
  vitestKit.useRealRun({
    package: '@leyyo/llm-voyage',
    target: 'Voyage AI API v1',
    kind: 'account',
  });
  test('[llm-t349] embeds and reranks on Voyage (waits for a Voyage account: LLM_VOYAGE_API_KEY)', async () => {
    const llm = LlmVoyage.create('real')
      .configure({
        apiKey: env['apiKey'],
        embeddingModel: env['embeddingModel'] ?? 'voyage-3.5-lite',
        rerankModel: env['rerankModel'] ?? 'rerank-2.5-lite',
      })
      .attach();
    try {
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

describe('Voyage on a fake server', () => {
  let server: TestHttpServer;
  let next: TestHttpReply | undefined;

  beforeAll(async () => {
    server = await testKit.httpServer((request) => {
      if (next !== undefined) {
        const reply = next;
        next = undefined;
        return reply;
      }
      const body = request.body as { input?: string[]; documents?: string[]; model: string };
      if (request.path === '/v1/embeddings') {
        return {
          body: {
            model: body.model,
            data: (body.input ?? [])
              .map((t, index) => ({ index, embedding: [t.length, index] }))
              .reverse(),
            usage: { total_tokens: (body.input ?? []).length },
          },
        };
      }
      return {
        body: {
          model: body.model,
          data: (body.documents ?? []).map((d, index) => ({
            index,
            relevance_score: d.length / 10,
          })),
          usage: { total_tokens: 11 },
        },
      };
    });
  });

  afterAll(async () => {
    await server.close();
  });

  afterEach(() => {
    next = undefined;
    llms.$testReset();
    config.$testReset();
    vi.unstubAllEnvs();
  });

  /** A connection to the fake server. */
  const voyage = async (name?: string, more: Record<string, unknown> = {}): Promise<LlmVoyage> => {
    const llm = LlmVoyage.create(name)
      .configure({
        apiKey: 'key-1',
        baseUrl: `${server.url}/v1/`,
        embeddingModel: 'voyage-3.5',
        rerankModel: 'rerank-2.5',
        ...more,
      })
      .attach();
    await llm.connect();
    return llm;
  };

  test('[llm-t350] embeds in requests of 1000 texts and reranks with top_k, as the caller of the key', async () => {
    const llm = LlmVoyage.create()
      .configure({
        apiKey: 'key-1',
        baseUrl: `${server.url}/v1`,
        embeddingModel: 'voyage-3.5',
        rerankModel: 'rerank-2.5',
        inputType: 'document',
      })
      .native({ headers: { 'x-team': 'search' } })
      .attach();
    await llm.connect();
    assert.equal(llm.hasRerank, true);
    assert.equal(llm.hasChat, false);
    const before = server.requests.length;
    const inputs = Array.from({ length: 1001 }, (_, index) => `t${String(index)}`);
    const embedded = await llm.embed({ inputs, dimensions: 512 });
    assert.equal(embedded.vectors.length, 1001);
    testMatch.same(embedded.vectors[1000], [5, 0]);
    testMatch.same(embedded.vectors[0], [2, 0]);
    assert.equal(embedded.inputTokens, 1001);
    const sent = server.requests.slice(before);
    assert.equal(sent.length, 2);
    testMatch.like(sent[0], {
      method: 'POST',
      path: '/v1/embeddings',
      headers: { authorization: 'Bearer key-1', 'x-team': 'search' },
      body: { model: 'voyage-3.5', input_type: 'document', output_dimension: 512 },
    });
    assert.equal((sent[1]?.body as { input: string[] }).input.length, 1);
    const ranked = await llm.rerank({ query: 'bike', documents: ['a', 'abc', 'ab'], topN: 2 });
    testMatch.same(ranked, {
      model: 'rerank-2.5',
      results: [
        { index: 1, score: 0.3, document: 'abc' },
        { index: 2, score: 0.2, document: 'ab' },
      ],
      inputTokens: 11,
    });
    testMatch.same(server.requests.at(-1)?.body, {
      model: 'rerank-2.5',
      query: 'bike',
      documents: ['a', 'abc', 'ab'],
      top_k: 2,
    });
  });

  test('[llm-t351] maps the HTTP statuses, a refused connection, retries and chats to the errors of the base', async () => {
    const llm = await voyage();
    next = {
      status: 429,
      headers: { 'retry-after': '3' },
      body: { detail: 'Rate limit reached' },
    };
    const quota = await testTool.rejectionOf(llm.embed({ inputs: ['a'] }));
    assert.ok(quota instanceof LlmQuotaError);
    assert.equal(quota.params['retryAfterMs'], 3000);
    const cause = quota.$causes[0];
    assert.ok(cause instanceof LlmHttpStatusError);
    testMatch.like(cause.params, {
      status: 429,
      path: '/embeddings',
      providerMessage: 'Rate limit reached',
    });
    next = { status: 401, body: { error: { message: 'bad key' } } };
    await assert.rejects(llm.rerank({ query: 'q', documents: ['a'] }), LlmAuthenticationError);
    next = { status: 402, body: 'Payment required' };
    const other = await testTool.rejectionOf(llm.embed({ inputs: ['a'] }));
    assert.ok(other instanceof LlmProviderError);
    testMatch.like(other.$causes[0], {
      params: { status: 402, providerMessage: 'Payment required' },
    });
    const down = LlmVoyage.create('down')
      .configure({ apiKey: 'k', baseUrl: 'http://127.0.0.1:9', embeddingModel: 'm' })
      .attach();
    await down.connect();
    await assert.rejects(down.embed({ inputs: ['a'] }), LlmUnavailableError);
    const retrying = LlmVoyage.create('retrying').configure({ maxRetries: 2 }).attach();
    assert.equal(await testTool.rejectionCodeOf(retrying.connect()), 'leyyo.llm.no-retries');
    const hello = { messages: [{ role: 'user', content: 'Hi' }] } as const;
    assert.equal(await testTool.rejectionCodeOf(llm.chat(hello)), 'leyyo.llm.no-chat');
  });

  test('[llm-t352] reads LLM_VOYAGE_*, seals the connection fields, pings what it has and reports its address', async () => {
    vi.stubEnv('LLM_VOYAGE_API_KEY', 'key-env');
    vi.stubEnv('LLM_VOYAGE_BASE_URL', `${server.url}/v1`);
    vi.stubEnv('LLM_VOYAGE_RERANK_MODEL', 'rerank-env');
    vi.stubEnv('LLM_VOYAGE_INPUT_TYPE', 'query');
    const llm = LlmVoyage.create().configure(LLM_VOYAGE_CONFIG).attach();
    config.load({ sources: [envSource()] });
    await llm.connect();
    testMatch.like(llm.$leyyo.options(), {
      apiKey: 'key-env',
      rerankModel: 'rerank-env',
      inputType: 'query',
    });
    const before = server.requests.length;
    await llm.ping();
    testMatch.like(server.requests.slice(before), [
      {
        path: '/v1/rerank',
        headers: { authorization: 'Bearer key-env' },
        body: { model: 'rerank-env' },
      },
    ]);
    const embedding = await voyage('embedding', { rerankModel: undefined });
    await embedding.ping();
    assert.equal(server.requests.at(-1)?.path, '/v1/embeddings');
    const bare = LlmVoyage.create('bare').configure({ baseUrl: server.url }).attach();
    await bare.connect();
    const count = server.requests.length;
    await bare.ping();
    assert.equal(server.requests.length, count);
    const sealed = registry
      .decoratorsOf(LlmVoyageConfig, { def: registry.get(Sealed) })
      .map((e) => e.member)
      .sort();
    testMatch.same(sealed, ['apiKey', 'baseUrl']);
    const accepted = llmTransportCheck({
      kind: 'voyage',
      attach: (name, address, insecure) =>
        LlmVoyage.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
