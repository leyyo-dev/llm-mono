import { Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmHttpOptions } from '@leyyo/llm';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmVoyageConfig`, its token in `.configure(...)`. */
export const LLM_VOYAGE_CONFIG = FQN.of('LlmVoyageConfig');

/** The options of a Voyage AI connection: the API key, the address and the inputType of the embeddings. */
export interface LlmVoyageOptions extends LlmHttpOptions {
  /** `input_type` of an embedding: `query` or `document` (Voyage prepends a prompt for retrieval); none when not given. */
  readonly inputType?: string | undefined;
}

/**
 * The config of a Voyage AI connection, `LLM_VOYAGE_*` (`_API_KEY`, `_BASE_URL`, `_EMBEDDING_MODEL`,
 * `_RERANK_MODEL`, `_INPUT_TYPE`, `_TIMEOUT_MS`, `_PING_TIMEOUT_MS`), read only when a connection uses it
 * (`.configure(LLM_VOYAGE_CONFIG)`). The driver loads no library, so there are no aliases.
 */
@Config(LLM_VOYAGE_CONFIG, { prefix: 'LLM_VOYAGE', onDemand: true })
export class LlmVoyageConfig extends LlmConfig implements LlmVoyageOptions {
  /** `LLM_VOYAGE_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_VOYAGE_BASE_URL`: another address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
  /** `LLM_VOYAGE_INPUT_TYPE`: `input_type` of an embedding. */
  @Field('leyyo.core.PlainText | undefined')
  inputType: string | undefined;
}
