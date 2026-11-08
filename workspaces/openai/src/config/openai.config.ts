import { Alias, Config, Field, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';

/** The FQN of `LlmOpenaiConfig`, its token in `.configure(...)`. */
export const LLM_OPENAI_CONFIG = 'leyyo.llm.openai.LlmOpenaiConfig';

/**
 * The options of an OpenAI connection: those of every driver, and where and as whom the client
 * calls. A server with the OpenAI chat API (vLLM, LM Studio, Groq, DeepSeek, Ollama at `/v1`, ...)
 * is OpenAI with its `baseUrl`.
 */
export interface LlmOpenaiOptions extends LlmOptions {
  /** The API key; required, and a server that needs none takes any text (`none`). */
  readonly apiKey?: string | undefined;
  /** The address of the API; `https://api.openai.com/v1` when missing. */
  readonly baseUrl?: string | undefined;
  /** The organization of the calls. */
  readonly organization?: string | undefined;
  /** The project of the calls. */
  readonly project?: string | undefined;
}

/**
 * The config of an OpenAI connection, `LLM_OPENAI_*` (`_API_KEY`, `_BASE_URL`, `_ORGANIZATION`,
 * `_PROJECT`, `_MODEL`, `_EMBEDDING_MODEL`, `_MAX_TOKENS`, `_TIMEOUT_MS`), read only when a
 * connection uses it (`.configure(LLM_OPENAI_CONFIG)`). The address, the organization and the
 * project fall back to the keys the OpenAI library reads itself (`OPENAI_BASE_URL`,
 * `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`); the API key has no fallback.
 */
@Config(LLM_OPENAI_CONFIG, { prefix: 'LLM_OPENAI', onDemand: true })
export class LlmOpenaiConfig extends LlmConfig implements LlmOpenaiOptions {
  /** `LLM_OPENAI_API_KEY`: the API key. */
  @Field('text | undefined') @Secret() apiKey: string | undefined;
  /** `LLM_OPENAI_BASE_URL`, or `OPENAI_BASE_URL`: the address of the API. */
  @Field('text | undefined') @Alias('OPENAI_BASE_URL') baseUrl: string | undefined;
  /** `LLM_OPENAI_ORGANIZATION`, or `OPENAI_ORG_ID`: the organization. */
  @Field('text | undefined') @Alias('OPENAI_ORG_ID') organization: string | undefined;
  /** `LLM_OPENAI_PROJECT`, or `OPENAI_PROJECT_ID`: the project. */
  @Field('text | undefined') @Alias('OPENAI_PROJECT_ID') project: string | undefined;
}
