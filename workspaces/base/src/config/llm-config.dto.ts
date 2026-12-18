import { Field, TransportInsecureConfig } from '@leyyo/core';
import type { LlmOptions } from '../options.ts';

/**
 * The fields every driver's config shares, `<PREFIX>_MODEL`, `_EMBEDDING_MODEL`, `_RERANK_MODEL`, `_MAX_TOKENS`,
 * `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`, `_MAX_RETRIES`, `_EAGER`, `_INSECURE_REASON`; the prices are
 * given in the options only. A driver's config class extends it under its own `@Config`. The
 * timeouts have no field initializer: their defaults (`LLM_DEFAULT_*_MS`) are the base's, the same
 * for options given in code and for the config.
 */
export class LlmConfig implements LlmOptions {
  /** The model of a chat that names none. */
  @Field('leyyo.core.PlainText | undefined')
  model: string | undefined;
  /** The model of an embedding that names none. */
  @Field('leyyo.core.PlainText | undefined')
  embeddingModel: string | undefined;
  /** The model of a reranking that names none. */
  @Field('leyyo.core.PlainText | undefined')
  rerankModel: string | undefined;
  /** The most tokens an answer may have when the call gives no `maxTokens`. */
  @Field('leyyo.core.Integer | undefined')
  maxTokens: number | undefined;
  /** How long a chat or an embedding may take; 10 minutes when not given, 0 turns it off. */
  @Field('leyyo.core.Integer | undefined')
  timeoutMs: number | undefined;
  /** How long a stream may wait for its next chunk; 2 minutes when not given, 0 turns it off. */
  @Field('leyyo.core.Integer | undefined')
  streamIdleTimeoutMs: number | undefined;
  /** How long the health check may take; 15 seconds when not given, 0 turns it off. */
  @Field('leyyo.core.Integer | undefined')
  pingTimeoutMs: number | undefined;
  /** How many times the library retries a failed call. */
  @Field('leyyo.core.Integer | undefined')
  maxRetries: number | undefined;
  /**
   * `<PREFIX>_EAGER`: the connection opens at start; off when missing (it opens on its first
   * call). `LLM_EAGER` wins over it.
   */
  @Field('boolean | undefined')
  eager: boolean | undefined;
  /** `<PREFIX>_INSECURE_REASON`: the exception from the transport policy, with its reason. */
  @Field(TransportInsecureConfig)
  insecure!: TransportInsecureConfig;
}
