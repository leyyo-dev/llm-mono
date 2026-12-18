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
import { LlmVoyageConfig, type LlmVoyageOptions } from './config/voyage.config.ts';

/** The answer of the embedding API. */
interface WireEmbeddings {
  readonly model: string;
  readonly data: readonly { readonly index: number; readonly embedding: number[] }[];
  readonly usage?: { readonly total_tokens?: number };
}

/** The answer of the rerank API. */
interface WireRerank {
  readonly model: string;
  readonly data: readonly { readonly index: number; readonly relevance_score: number }[];
  readonly usage?: { readonly total_tokens?: number };
}

/**
 * The setup of `LlmVoyage`: `.configure(...)`, `.native(...)` with `baseUrl`, `headers` and `fetch`
 * (the API key and the address of the options win), `.attach()`.
 */
export class LlmVoyageSetup extends LlmSetup<
  LlmVoyage,
  LlmVoyageOptions,
  LlmVoyageOptions,
  LlmHttpLibrary
> {}

/**
 * Embeddings and reranking of Voyage AI, on its HTTP API with `fetch` (no library):
 * `LlmVoyage.create().configure(LLM_VOYAGE_CONFIG).attach()` reads `LLM_VOYAGE_*`,
 * `.configure({ apiKey, rerankModel: 'rerank-2.5', embeddingModel: 'voyage-3.5' })` takes the options.
 *
 * Differences from the other drivers:
 * - It does not chat (`hasChat` is `false`): `chat`, `stream` and `run` refuse with
 *   `leyyo.llm.no-chat`.
 * - An embedding takes at most 1000 texts per request; more go in several requests.
 * - `inputType` is Voyage's `input_type` (`query`, `document`) for every embedding of the
 *   connection: a service that embeds both opens two connections.
 * - `dimensions` is `output_dimension` (the voyage-3.5 and voyage-code-3 models).
 * - `topN` of a reranking is `top_k`.
 * - It sends every call once: `maxRetries` above 0 stops `connect`.
 * - The health check embeds `ping` on the `embeddingModel`, else reranks it on the
 *   `rerankModel`; without either it calls nothing.
 */
export class LlmVoyage extends LlmHttpBase<LlmVoyageOptions> {
  override readonly hasRerank: boolean = true;
  protected readonly defaultBaseUrl: string = 'https://api.voyageai.com/v1';
  /** The most texts of one embedding request. */
  protected readonly maxEmbedInputs: number = 1000;

  /** The setup of a Voyage AI connection. */
  static create(name?: string): LlmVoyageSetup {
    return new LlmVoyageSetup(
      name,
      (settings, n, library, hooks) => new LlmVoyage(n, settings, library, hooks),
      LlmVoyageConfig,
      'LlmVoyage',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmVoyageOptions, LlmVoyageOptions>,
    library: LlmHttpLibrary | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('voyage', name, settings, library, hooks);
  }

  protected override async embedTexts(
    native: LlmHttpClient,
    embedding: LlmEmbedding,
  ): Promise<LlmEmbedded> {
    const { inputType } = this.resolved();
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
          ...(inputType === undefined ? {} : { input_type: inputType }),
          ...(embedding.dimensions === undefined ? {} : { output_dimension: embedding.dimensions }),
        },
        embedding,
      );
      model = response.model;
      inputTokens += response.usage?.total_tokens ?? 0;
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
        ...(reranking.topN === undefined ? {} : { top_k: reranking.topN }),
      },
      reranking,
    );
    return {
      model: response.model,
      results: response.data.map((r) => ({ index: r.index, score: r.relevance_score })),
      inputTokens: response.usage?.total_tokens ?? 0,
    };
  }
}
