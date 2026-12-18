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
import { LlmCohereConfig, type LlmCohereOptions } from './config/cohere.config.ts';

/** The answer of the embedding API. */
interface WireEmbeddings {
  readonly embeddings: { readonly float?: number[][] };
  readonly meta?: { readonly billed_units?: { readonly input_tokens?: number } };
}

/** The answer of the rerank API. */
interface WireRerank {
  readonly results: readonly { readonly index: number; readonly relevance_score: number }[];
  readonly meta?: { readonly tokens?: { readonly input_tokens?: number } };
}

/**
 * The setup of `LlmCohere`: `.configure(...)`, `.native(...)` with `baseUrl`, `headers` and `fetch`
 * (the API key and the address of the options win), `.attach()`.
 */
export class LlmCohereSetup extends LlmSetup<
  LlmCohere,
  LlmCohereOptions,
  LlmCohereOptions,
  LlmHttpLibrary
> {}

/**
 * Embeddings and reranking of Cohere, on its HTTP API with `fetch` (no library):
 * `LlmCohere.create().configure(LLM_COHERE_CONFIG).attach()` reads `LLM_COHERE_*`,
 * `.configure({ apiKey, rerankModel: 'rerank-v3.5', embeddingModel: 'embed-v4.0' })` takes the options.
 *
 * Differences from the other drivers:
 * - It does not chat (`hasChat` is `false`): `chat`, `stream` and `run` refuse with
 *   `leyyo.llm.no-chat`.
 * - Only embeddings and reranking: the chat of Cohere's Command models is not here yet
 *   (`hasChat` is `false`).
 * - An embedding takes at most 96 texts per request; more go in several requests. The answer does
 *   not name its model, so the request's is given.
 * - `inputType` is Cohere's `input_type` for every embedding of the connection
 *   (`search_document` by default): a service that embeds both documents and queries opens two
 *   connections.
 * - `dimensions` is `output_dimension` (embed-v4.0).
 * - A reranking's tokens are `meta.tokens.input_tokens`; Cohere bills search units.
 * - It sends every call once: `maxRetries` above 0 stops `connect`.
 * - The health check embeds `ping` on the `embeddingModel`, else reranks it on the
 *   `rerankModel`; without either it calls nothing.
 */
export class LlmCohere extends LlmHttpBase<LlmCohereOptions> {
  override readonly hasRerank: boolean = true;
  protected readonly defaultBaseUrl: string = 'https://api.cohere.com';
  /** The most texts of one embedding request. */
  protected readonly maxEmbedInputs: number = 96;

  /** The setup of a Cohere connection. */
  static create(name?: string): LlmCohereSetup {
    return new LlmCohereSetup(
      name,
      (settings, n, library, hooks) => new LlmCohere(n, settings, library, hooks),
      LlmCohereConfig,
      'LlmCohere',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmCohereOptions, LlmCohereOptions>,
    library: LlmHttpLibrary | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('cohere', name, settings, library, hooks);
  }

  protected override async embedTexts(
    native: LlmHttpClient,
    embedding: LlmEmbedding,
  ): Promise<LlmEmbedded> {
    const { inputType } = this.resolved();
    const vectors: number[][] = [];
    let inputTokens = 0;
    for (let start = 0; start < embedding.inputs.length; start += this.maxEmbedInputs) {
      const inputs = embedding.inputs.slice(start, start + this.maxEmbedInputs);
      const response = await this.post<WireEmbeddings>(
        native,
        '/v2/embed',
        {
          model: embedding.model,
          texts: inputs,
          input_type: inputType ?? 'search_document',
          embedding_types: ['float'],
          ...(embedding.dimensions === undefined ? {} : { output_dimension: embedding.dimensions }),
        },
        embedding,
      );
      inputTokens += response.meta?.billed_units?.input_tokens ?? 0;
      vectors.push(...(response.embeddings.float ?? []));
    }
    return { model: embedding.model, vectors, inputTokens };
  }

  protected override async rerankDocuments(
    native: LlmHttpClient,
    reranking: LlmReranking,
  ): Promise<LlmReranked> {
    const response = await this.post<WireRerank>(
      native,
      '/v2/rerank',
      {
        model: reranking.model,
        query: reranking.query,
        documents: reranking.documents,
        ...(reranking.topN === undefined ? {} : { top_n: reranking.topN }),
      },
      reranking,
    );
    return {
      model: reranking.model,
      results: response.results.map((r) => ({ index: r.index, score: r.relevance_score })),
      inputTokens: response.meta?.tokens?.input_tokens ?? 0,
    };
  }
}
