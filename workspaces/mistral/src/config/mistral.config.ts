import { Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmMistralConfig`, its token in `.configure(...)`. */
export const LLM_MISTRAL_CONFIG = FQN.of('LlmMistralConfig');

/** The options of a Mistral connection: those of every driver, the API key and the address. */
export interface LlmMistralOptions extends LlmOptions {
  /** The API key. */
  readonly apiKey?: string | undefined;
  /** The address of the API; Mistral's own when missing. */
  readonly baseUrl?: string | undefined;
}

/**
 * The config of a Mistral connection, `LLM_MISTRAL_*` (`_API_KEY`, `_BASE_URL`, `_MODEL`,
 * `_EMBEDDING_MODEL`, `_MAX_TOKENS`, `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`,
 * `_MAX_RETRIES`), read only when a connection uses it (`.configure(LLM_MISTRAL_CONFIG)`). The
 * Mistral library reads only `MISTRAL_API_KEY` itself, a secret, so there are no aliases.
 */
@Config(LLM_MISTRAL_CONFIG, { prefix: 'LLM_MISTRAL', onDemand: true })
export class LlmMistralConfig extends LlmConfig implements LlmMistralOptions {
  /** `LLM_MISTRAL_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_MISTRAL_BASE_URL`: another address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
}
