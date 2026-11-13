import { Field } from '@leyyo/core';
import type { LlmOptions } from '../options.ts';

/**
 * The fields every driver's config shares, `<PREFIX>_MODEL`, `_EMBEDDING_MODEL`, `_MAX_TOKENS`,
 * `_TIMEOUT_MS`, `_MAX_RETRIES`; the prices are given in the options only. A driver's config class
 * extends it under its own `@Config`.
 */
export class LlmConfig implements LlmOptions {
  /** The model of a chat that names none. */
  @Field('text | undefined') model: string | undefined;
  /** The model of an embedding that names none. */
  @Field('text | undefined') embeddingModel: string | undefined;
  /** The most tokens an answer may have when the call gives no `maxTokens`. */
  @Field('integer | undefined') maxTokens: number | undefined;
  /** How long a call may take. */
  @Field('integer | undefined') timeoutMs: number | undefined;
  /** How many times the library retries a failed call. */
  @Field('integer | undefined') maxRetries: number | undefined;
}
