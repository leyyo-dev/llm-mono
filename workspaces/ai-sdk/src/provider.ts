import type { EmbeddingModelV4, ImageModelV4, LanguageModelV4, ProviderV4 } from '@ai-sdk/provider';
import type { LlmBase } from '@leyyo/llm';
import { LeyyoEmbeddingModel } from './embedding-model.ts';
import { LeyyoLanguageModel } from './language-model.ts';
import { aiSdkShared } from './shared.ts';

/** The options of an AI SDK provider over a Leyyo LLM. */
export interface LeyyoProviderOptions {
  /** The Leyyo LLM, by its name in the pool (`llms`) or itself; `main` when not given. */
  readonly llm?: string | LlmBase;
}

/**
 * A Vercel AI SDK provider (specification `v4`) over a Leyyo LLM: its language and embedding
 * models, for `createProviderRegistry({ leyyo: new LeyyoProvider({ llm: 'summary' }) })`. A model
 * id of `''` is the model of the LLM's options. It has no image models.
 */
export class LeyyoProvider implements ProviderV4 {
  /** The specification of the AI SDK the provider implements. */
  readonly specificationVersion = 'v4';
  private readonly _llm: string | LlmBase | undefined;

  /** Takes the LLM; when given by its name, it is looked up at each call. */
  constructor(options: LeyyoProviderOptions = {}) {
    this._llm = options.llm;
  }

  /** The language model of the id; `''` for the model of the LLM's options. */
  languageModel(modelId: string): LanguageModelV4 {
    return new LeyyoLanguageModel({
      ...(this._llm === undefined ? {} : { llm: this._llm }),
      ...(modelId === '' ? {} : { model: modelId }),
    });
  }

  /** The embedding model of the id; `''` for the embedding model of the LLM's options. */
  embeddingModel(modelId: string): EmbeddingModelV4 {
    return new LeyyoEmbeddingModel({
      ...(this._llm === undefined ? {} : { llm: this._llm }),
      ...(modelId === '' ? {} : { model: modelId }),
    });
  }

  /**
   * None: a Leyyo LLM makes no images.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported`.
   */
  imageModel(modelId: string): ImageModelV4 {
    throw aiSdkShared.unsupported(
      `the image model ${modelId}`,
      'Make images with a provider of the AI SDK that has image models; a Leyyo LLM chats and embeds only.',
    );
  }
}
