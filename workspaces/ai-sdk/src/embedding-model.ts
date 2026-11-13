import type {
  EmbeddingModelV4,
  EmbeddingModelV4CallOptions,
  EmbeddingModelV4Result,
} from '@ai-sdk/provider';
import type { LlmBase } from '@leyyo/llm';
import { aiSdkShared } from './shared.ts';

/** The options of an AI SDK embedding model over a Leyyo LLM. */
export interface LeyyoEmbeddingModelOptions {
  /** The Leyyo LLM, by its name in the pool (`llms`) or itself; `main` when not given. */
  readonly llm?: string | LlmBase;
  /** The model of the embeddings; the `embeddingModel` of the LLM's options when not given. */
  readonly model?: string;
}

/**
 * A Vercel AI SDK embedding model (specification `v4`) over a Leyyo LLM, so `embed` and
 * `embedMany` of the AI SDK run on any driver that makes embeddings:
 * `embedMany({ model: new LeyyoEmbeddingModel({ llm: 'search' }), values })`. It maps the values,
 * `dimensions`, the abort signal and the tokens; errors of the LLM pass through unchanged, and
 * headers other than the AI SDK's `user-agent` or `providerOptions.leyyo` are refused with the
 * developer error `leyyo.llm.ai-sdk.unsupported`.
 */
export class LeyyoEmbeddingModel implements EmbeddingModelV4 {
  /** The specification of the AI SDK the model implements. */
  readonly specificationVersion = 'v4';
  /** The provider, for the logs of the AI SDK. */
  readonly provider = 'leyyo';
  /** No limit of its own: the driver sends all values of a call. */
  readonly maxEmbeddingsPerCall = undefined;
  /** Calls may run at the same time. */
  readonly supportsParallelCalls = true;
  private readonly _llm: string | LlmBase | undefined;
  private readonly _model: string | undefined;

  /** Takes the LLM and the model; the LLM is looked up at each call when given by its name. */
  constructor(options: LeyyoEmbeddingModelOptions = {}) {
    this._llm = options.llm;
    this._model = options.model;
  }

  /** The Leyyo LLM under it. */
  get llm(): LlmBase {
    return aiSdkShared.llmOf(this._llm);
  }

  /** The model of the embeddings: the one given, else the LLM's, else the name of the LLM. */
  get modelId(): string {
    return this._model ?? this.llm.embeddingModel ?? this.llm.name;
  }

  /**
   * Turns the values into vectors.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported`, and the errors of `LlmBase.embed`.
   */
  async doEmbed(options: EmbeddingModelV4CallOptions): Promise<EmbeddingModelV4Result> {
    const headers = Object.entries(options.headers ?? {}).filter(
      ([key]) => key.toLowerCase() !== 'user-agent',
    );
    if (headers.length > 0) {
      throw aiSdkShared.unsupported(
        'headers',
        'Leave headers out of the call; give them to the client of the Leyyo connection with .native(...).',
      );
    }
    const own = options.providerOptions?.['leyyo'];
    if (own !== undefined && Object.keys(own).length > 0) {
      throw aiSdkShared.unsupported(
        'providerOptions.leyyo',
        'Leave providerOptions.leyyo out of the call; a Leyyo LLM takes no provider options.',
      );
    }
    const response = await this.llm.embed({
      inputs: options.values,
      ...(this._model === undefined ? {} : { model: this._model }),
      ...(options.dimensions === undefined ? {} : { dimensions: options.dimensions }),
      ...(options.abortSignal === undefined ? {} : { signal: options.abortSignal }),
    });
    return {
      embeddings: response.vectors.map((v) => [...v]),
      usage: { tokens: response.inputTokens },
      warnings: [],
    };
  }
}
