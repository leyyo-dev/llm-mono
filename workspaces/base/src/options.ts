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
}
