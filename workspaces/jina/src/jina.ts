import type { HookSet } from '@leyyo/core';
import {
  LlmHttpBase,
  LlmSetup,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmHook,
  type LlmHttpClient,
  type LlmHttpLibrary,
  type LlmReranked,
  type LlmReranking,
  type LlmSettings,
} from '@leyyo/llm';
import { LlmJinaConfig, type LlmJinaOptions } from './config/jina.config.ts';

/** The answer of the embedding API. */
interface WireEmbeddings {
  readonly model: string;
  readonly data: readonly { readonly index: number; readonly embedding: number[] }[];
  readonly usage?: { readonly total_tokens?: number; readonly prompt_tokens?: number };
}

/** The answer of the rerank API. */
interface WireRerank {
  readonly model: string;
  readonly results: readonly { readonly index: number; readonly relevance_score: number }[];
  readonly usage?: { readonly total_tokens?: number };
}

/**
 * The setup of `LlmJina`: `.configure(...)`, `.native(...)` with `baseUrl`, `headers` and `fetch`
 * (the API key and the address of the options win), `.attach()`.
 */
export class LlmJinaSetup extends LlmSetup<
  LlmJina,
  LlmJinaOptions,
  LlmJinaOptions,
  LlmHttpLibrary
> {}

/**
 * Embeddings and reranking of Jina AI, on its HTTP API with `fetch` (no library):
 * `LlmJina.create().configure(LLM_JINA_CONFIG).attach()` reads `LLM_JINA_*`,
 * `.configure({ apiKey, rerankModel: 'jina-reranker-v2-base-multilingual', embeddingModel: 'jina-embeddings-v3' })` takes the options.
 *
 * Differences from the other drivers:
 * - It does not chat (`hasChat` is `false`): `chat`, `stream` and `run` refuse with
 *   `leyyo.llm.no-chat`.
 * - An embedding takes at most 2048 texts per request; more go in several requests.
 * - `task` is Jina's `task` (`retrieval.query`, `retrieval.passage`, ...) for every embedding of
 *   the connection: a service that embeds both opens two connections.
 * - `dimensions` is `dimensions` (the Matryoshka models, jina-embeddings-v3 and later).
 * - A reranking asks no documents back (`return_documents: false`); the base adds them.
 * - It sends every call once: `maxRetries` above 0 stops `connect`.
 * - The health check embeds `ping` on the `embeddingModel`, else reranks it on the
 *   `rerankModel`; without either it calls nothing.
 */
export class LlmJina extends LlmHttpBase<LlmJinaOptions> {
  override readonly hasRerank: boolean = true;
  protected readonly defaultBaseUrl: string = 'https://api.jina.ai/v1';
  /** The most texts of one embedding request. */
  protected readonly maxEmbedInputs: number = 2048;

  /** The setup of a Jina AI connection. */
  static create(name?: string): LlmJinaSetup {
    return new LlmJinaSetup(
      name,
      (settings, n, library, hooks) => new LlmJina(n, settings, library, hooks),
      LlmJinaConfig,
      'LlmJina',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmJinaOptions, LlmJinaOptions>,
    library: LlmHttpLibrary | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('jina', name, settings, library, hooks);
  }

  protected override async embedTexts(
    native: LlmHttpClient,
    embedding: LlmEmbedding,
  ): Promise<LlmEmbedded> {
    const { task } = this.resolved();
    const vectors: number[][] = [];
    let model = embedding.model;
    let inputTokens = 0;
    for (let start = 0; start < embedding.inputs.length; start += this.maxEmbedInputs) {
      const inputs = embedding.inputs.slice(start, start + this.maxEmbedInputs);
      const response = await this.post<WireEmbeddings>(
        native,
        '/embeddings',
        {
          model: embedding.model,
          input: inputs,
          ...(task === undefined ? {} : { task }),
          ...(embedding.dimensions === undefined ? {} : { dimensions: embedding.dimensions }),
        },
        embedding,
      );
      model = response.model;
      inputTokens += response.usage?.prompt_tokens ?? response.usage?.total_tokens ?? 0;
      vectors.push(...[...response.data].sort((a, b) => a.index - b.index).map((d) => d.embedding));
    }
    return { model, vectors, inputTokens };
  }

  protected override async rerankDocuments(
    native: LlmHttpClient,
    reranking: LlmReranking,
  ): Promise<LlmReranked> {
    const response = await this.post<WireRerank>(
      native,
      '/rerank',
      {
        model: reranking.model,
        query: reranking.query,
        documents: reranking.documents,
        return_documents: false,
        ...(reranking.topN === undefined ? {} : { top_n: reranking.topN }),
      },
      reranking,
    );
    return {
      model: response.model,
      results: response.results.map((r) => ({ index: r.index, score: r.relevance_score })),
      inputTokens: response.usage?.total_tokens ?? 0,
    };
  }
}
