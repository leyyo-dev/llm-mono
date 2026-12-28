import { Alias, Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmAnthropicConfig`, its token in `.configure(...)`. */
export const LLM_ANTHROPIC_CONFIG = FQN.of('LlmAnthropicConfig');

/** The options of an Anthropic connection: those of every driver, the API key and the address. */
export interface LlmAnthropicOptions extends LlmOptions {
  /** The API key; `.native({ authToken })` takes a bearer token instead. */
  readonly apiKey?: string | undefined;
  /** The address of the API; `https://api.anthropic.com` when missing. */
  readonly baseUrl?: string | undefined;
}

/**
 * The config of an Anthropic connection, `LLM_ANTHROPIC_*` (`_API_KEY`, `_BASE_URL`, `_MODEL`,
 * `_MAX_TOKENS`, `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`, `_MAX_RETRIES`),
 * read only when a connection uses it (`.configure(LLM_ANTHROPIC_CONFIG)`). The address falls back
 * to `ANTHROPIC_BASE_URL`, which the Anthropic library reads itself; the API key has no fallback.
 * Anthropic makes no embeddings, so `_EMBEDDING_MODEL` is not used.
 */
@Config(LLM_ANTHROPIC_CONFIG, { prefix: 'LLM_ANTHROPIC', onDemand: true })
export class LlmAnthropicConfig extends LlmConfig implements LlmAnthropicOptions {
  /** `LLM_ANTHROPIC_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_ANTHROPIC_BASE_URL`, or `ANTHROPIC_BASE_URL`: the address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('ANTHROPIC_BASE_URL')
  @Sealed()
  baseUrl: string | undefined;
}
