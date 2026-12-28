import { Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmHttpOptions } from '@leyyo/llm';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmCohereConfig`, its token in `.configure(...)`. */
export const LLM_COHERE_CONFIG = FQN.of('LlmCohereConfig');

/** The options of a Cohere connection: the API key, the address and the inputType of the embeddings. */
export interface LlmCohereOptions extends LlmHttpOptions {
  /** `input_type` of an embedding: `search_document` (default), `search_query`, `classification` or `clustering`; the embed v3 models and later need one. */
  readonly inputType?: string | undefined;
}

/**
 * The config of a Cohere connection, `LLM_COHERE_*` (`_API_KEY`, `_BASE_URL`, `_MODEL`, `_MAX_TOKENS`, `_STREAM_IDLE_TIMEOUT_MS`, `_EMBEDDING_MODEL`,
 * `_RERANK_MODEL`, `_INPUT_TYPE`, `_TIMEOUT_MS`, `_PING_TIMEOUT_MS`), read only when a connection uses it
 * (`.configure(LLM_COHERE_CONFIG)`). The driver loads no library, so there are no aliases.
 */
@Config(LLM_COHERE_CONFIG, { prefix: 'LLM_COHERE', onDemand: true })
export class LlmCohereConfig extends LlmConfig implements LlmCohereOptions {
  /** `LLM_COHERE_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_COHERE_BASE_URL`: another address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
  /** `LLM_COHERE_INPUT_TYPE`: `input_type` of an embedding. */
  @Field('leyyo.core.PlainText | undefined')
  inputType: string | undefined;
}
