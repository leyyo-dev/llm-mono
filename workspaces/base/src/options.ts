import type { LlmPrice } from './types.ts';

/**
 * The options every driver shares: the defaults of the calls. Each driver's options extend them
 * with what its client needs (`LlmOpenaiOptions`: the API key, the address, ...).
 */
export interface LlmOptions {
  /** The model of a chat that names none, e.g. `gpt-5-mini`. */
  readonly model?: string | undefined;
  /** The model of an embedding that names none, e.g. `text-embedding-3-small`. */
  readonly embeddingModel?: string | undefined;
  /** The most tokens an answer may have when the call gives no `maxTokens`. */
  readonly maxTokens?: number | undefined;
  /**
   * How long a call may take; it fails with `LlmUnavailableError` after that. A stream may wait
   * this long for each of its chunks.
   */
  readonly timeoutMs?: number | undefined;
  /**
   * How many times the library retries a call that failed for a reason worth retrying (a
   * connection error, 408, 429, 5xx), with its own backoff; the library's default (2 for most)
   * when not given, 0 turns it off. A driver whose library cannot retry refuses more than 0.
   */
  readonly maxRetries?: number | undefined;
  /**
   * The prices of the models, by the model's name as a call names it or as the provider answers
   * (`gpt-5-mini`); a priced model's usage gets its `cost`, and `llm_cost_total` counts it.
   */
  readonly prices?: Readonly<Record<string, LlmPrice>> | undefined;
}
