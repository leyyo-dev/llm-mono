import { Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmOllamaConfig`, its token in `.configure(...)`. */
export const LLM_OLLAMA_CONFIG = FQN.of('LlmOllamaConfig');

/** The options of an Ollama connection: those of every driver, the address and an API key. */
export interface LlmOllamaOptions extends LlmOptions {
  /** The address of the server; `http://127.0.0.1:11434` when missing. */
  readonly baseUrl?: string | undefined;
  /** An API key, sent as a bearer token: Ollama's cloud (`https://ollama.com`) or a proxy. */
  readonly apiKey?: string | undefined;
}

/**
 * The config of an Ollama connection, `LLM_OLLAMA_*` (`_BASE_URL`, `_API_KEY`, `_MODEL`,
 * `_EMBEDDING_MODEL`, `_MAX_TOKENS`, `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`,
 * `_MAX_RETRIES`), read only when a connection uses it (`.configure(LLM_OLLAMA_CONFIG)`). The
 * Ollama library reads only `OLLAMA_API_KEY` itself, a secret, so there are no aliases.
 */
@Config(LLM_OLLAMA_CONFIG, { prefix: 'LLM_OLLAMA', onDemand: true })
export class LlmOllamaConfig extends LlmConfig implements LlmOllamaOptions {
  /** `LLM_OLLAMA_BASE_URL`: the address of the server. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
  /** `LLM_OLLAMA_API_KEY`: an API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
}
