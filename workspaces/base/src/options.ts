import type { TransportInsecure, TransportTls } from '@leyyo/core';
import type { LlmConnectionScope } from './llm-connection-scope.ts';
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
  /** The model of a reranking that names none, e.g. `rerank-2.5`. */
  readonly rerankModel?: string | undefined;
  /** The most tokens an answer may have when the call gives no `maxTokens`. */
  readonly maxTokens?: number | undefined;
  /**
   * How long a chat or an embedding may take as a whole; it fails with `LlmTimeoutError` after
   * that. A ceiling that only stops waiting forever (a half-open connection, a server that stalls
   * after its headers): 10 minutes (`LLM_DEFAULT_TIMEOUT_MS`) when not given, as long answers
   * exist; 0 turns it off. A stream is bounded by `streamIdleTimeoutMs` instead. Node's `fetch`
   * stops an answer whose headers take more than 5 minutes first (`LlmTimeoutError` with `reason`
   * `UND_ERR_HEADERS_TIMEOUT`): an answer that may take longer is asked as a stream.
   */
  readonly timeoutMs?: number | undefined;
  /**
   * How long a stream may wait for its next chunk from the provider; it fails with
   * `LlmTimeoutError` after that. Only the wait for the provider counts, never the time the
   * caller takes with a chunk. 2 minutes (`LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS`) when not given; 0
   * turns it off.
   */
  readonly streamIdleTimeoutMs?: number | undefined;
  /**
   * How long the health check (`ping`) may take; it fails with `LlmTimeoutError` after that, so
   * the probe of an optional connection always comes back. 15 seconds
   * (`LLM_DEFAULT_PING_TIMEOUT_MS`) when not given; 0 turns it off.
   */
  readonly pingTimeoutMs?: number | undefined;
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
  /**
   * Whether the connection opens at start. Off by default (on for the memory driver): an LLM
   * connection only makes calls, so it opens on its first call (a chat, a stream, an embedding, a
   * ping), where the driver loads its library and makes its client, and a wrong secret shows there.
   * Its config is still read and checked at start. `LLM_EAGER` wins over it.
   */
  readonly eager?: boolean | undefined;
  /**
   * How long the client of the connection lives: `process` (default), one client for the process;
   * `request`, one client per request, only on a driver that runs per request
   * (`connectionScopes`), else a developer error (`leyyo.llm.unsupported-scope`). Given in code
   * only: no driver config reads it, as it follows the runtime, not the deployment.
   * It never opens at start: with `eager: true` or `LLM_EAGER=true` the request scope is a
   * developer error (`leyyo.llm.eager-request`).
   */
  readonly connectionScope?: LlmConnectionScope | undefined;
  /**
   * The exception of the connection from the transport policy of `@leyyo/core` (`transportPolicy`,
   * common-1660): an address of the driver that leaves the machine without verified TLS (an
   * `http://` base URL or endpoint off loopback) is refused at attach, or at start for a config,
   * unless the connection has `insecure: { reason }` (`LLM_<DRIVER>_INSECURE_REASON`). The reason
   * is required in `staging` and `production`; every exception is warned about once and listed in
   * the health output (`transport-exceptions`).
   */
  readonly insecure?: TransportInsecure | undefined;
}

/**
 * An address a driver opens, as it reports it to the transport policy of `@leyyo/core`
 * (`transportOf`).
 */
export interface LlmTransport {
  /** The URL or `host[:port]` the driver connects to, after its defaults and `.native(...)`. */
  readonly address: string;
  /**
   * How it is protected as the driver opens it; read from the scheme when missing: `https:` (and
   * `wss:`) is `verified`, anything else `none`.
   */
  readonly tls?: TransportTls | undefined;
  /** Whether it carries credentials (a key, a token, a signature); `true` when missing. */
  readonly hasCredentials?: boolean | undefined;
}
