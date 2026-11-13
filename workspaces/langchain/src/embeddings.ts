import { Embeddings, type EmbeddingsParams } from '@langchain/core/embeddings';
import type { LlmBase } from '@leyyo/llm';
import { langChainShared } from './shared.ts';

/** The fields of `LeyyoEmbeddings`: the LLM, the model and the size of the vectors. */
export interface LeyyoEmbeddingsFields extends EmbeddingsParams {
  /** The Leyyo LLM, by its name in the pool (`llms`) or itself; `main` when not given. */
  readonly llm?: string | LlmBase;
  /** The model of the embeddings; the `embeddingModel` of the LLM's options when not given. */
  readonly model?: string;
  /** The number of values of each vector, for models that can shorten them. */
  readonly dimensions?: number;
}

/**
 * LangChain embeddings over a Leyyo LLM, so vector stores and retrievers of LangChain embed with
 * any driver that makes embeddings: `new LeyyoEmbeddings({ llm: 'search' })`. Every text is one
 * vector; the errors of the LLM (`@leyyo/llm`) pass through unchanged, without LangChain's retries
 * (the drivers' libraries retry on their own).
 */
export class LeyyoEmbeddings extends Embeddings {
  /** The model of the embeddings, when given. */
  readonly model: string | undefined;
  /** The number of values of each vector, when given. */
  readonly dimensions: number | undefined;
  private readonly _llm: string | LlmBase | undefined;

  /** Takes the LLM, the model and the size of the vectors. */
  constructor(fields: LeyyoEmbeddingsFields = {}) {
    super(fields);
    this._llm = fields.llm;
    this.model = fields.model;
    this.dimensions = fields.dimensions;
  }

  /** The Leyyo LLM under it; looked up at each call when given by its name. */
  get llm(): LlmBase {
    return langChainShared.llmOf(this._llm);
  }

  /**
   * The vectors of the texts, in their order.
   * @throws {DeveloperError} `leyyo.llm.no-embeddings` and the other errors of `LlmBase.embed`.
   */
  async embedDocuments(documents: string[]): Promise<number[][]> {
    if (documents.length === 0) {
      return [];
    }
    const response = await this.llm.embed({
      inputs: documents,
      ...(this.model === undefined ? {} : { model: this.model }),
      ...(this.dimensions === undefined ? {} : { dimensions: this.dimensions }),
    });
    return response.vectors.map((v) => [...v]);
  }

  /**
   * The vector of one text.
   * @throws {DeveloperError} `leyyo.llm.no-embeddings` and the other errors of `LlmBase.embed`.
   */
  async embedQuery(document: string): Promise<number[]> {
    const [vector] = await this.embedDocuments([document]);
    return vector ?? [];
  }
}
