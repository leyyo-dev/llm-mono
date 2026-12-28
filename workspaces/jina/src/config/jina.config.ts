import { Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmHttpOptions } from '@leyyo/llm';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmJinaConfig`, its token in `.configure(...)`. */
export const LLM_JINA_CONFIG = FQN.of('LlmJinaConfig');

/** The options of a Jina AI connection: the API key, the address and the task of the embeddings. */
export interface LlmJinaOptions extends LlmHttpOptions {
  /** `task` of an embedding, e.g. `retrieval.query`, `retrieval.passage`, `text-matching`; none when not given. */
  readonly task?: string | undefined;
}

/**
 * The config of a Jina AI connection, `LLM_JINA_*` (`_API_KEY`, `_BASE_URL`, `_EMBEDDING_MODEL`,
 * `_RERANK_MODEL`, `_TASK`, `_TIMEOUT_MS`, `_PING_TIMEOUT_MS`), read only when a connection uses it
 * (`.configure(LLM_JINA_CONFIG)`). The driver loads no library, so there are no aliases.
 */
@Config(LLM_JINA_CONFIG, { prefix: 'LLM_JINA', onDemand: true })
export class LlmJinaConfig extends LlmConfig implements LlmJinaOptions {
  /** `LLM_JINA_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_JINA_BASE_URL`: another address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
  /** `LLM_JINA_TASK`: `task` of an embedding, e.g. `retrieval.query`, `retrieval.passage`, `text-matching`; none when not given. */
  @Field('leyyo.core.PlainText | undefined')
  task: string | undefined;
}
