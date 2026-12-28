import { Alias, Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';
import type { OpenaiApi } from '../openai-api.ts';
import type { OpenaiPreset } from '../openai-preset.ts';
import type { OpenaiComputerUse } from '../types.ts';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmOpenaiConfig`, its token in `.configure(...)`. */
export const LLM_OPENAI_CONFIG = FQN.of('LlmOpenaiConfig');

/**
 * The options of an OpenAI connection: those of every driver, and where and as whom the client
 * calls. A server with the OpenAI chat API (vLLM, LM Studio, Groq, DeepSeek, Ollama at `/v1`, ...)
 * is OpenAI with its `baseUrl`.
 */
export interface LlmOpenaiOptions extends LlmOptions {
  /** The API key; required, and a server that needs none takes any text (`none`). */
  readonly apiKey?: string | undefined;
  /** The address of the API; the preset's, else `https://api.openai.com/v1`, when missing. */
  readonly baseUrl?: string | undefined;
  /**
   * A compatible provider by name (`groq`, `together`, `openrouter`, `deepseek`, `xai`): the
   * address of its API (`OPENAI_PRESET_URLS`), when neither `baseUrl` nor `.native(...)` gives one.
   * The model stays the application's; the providers rename theirs too often for a default.
   */
  readonly preset?: OpenaiPreset | undefined;
  /** The organization of the calls. */
  readonly organization?: string | undefined;
  /** The project of the calls. */
  readonly project?: string | undefined;
  /**
   * The API of the calls: `chat-completions` (the default; the compatible servers have only it)
   * or `responses`, OpenAI's Responses API with its built-in tools.
   */
  readonly api?: OpenaiApi | undefined;
  /** Gives the model OpenAI's web search tool; the Responses API only. */
  readonly webSearch?: boolean | undefined;
  /** Gives the model OpenAI's file search tool over these vector stores; the Responses API only. */
  readonly fileSearchStores?: readonly string[] | undefined;
  /**
   * Gives the model OpenAI's computer use tool (`computer_use_preview`) for this display; the
   * Responses API only, with a computer use model (`computer-use-preview`). Its calls come in the
   * answer as tool calls named `openaiComputer.toolName`; options of code only, not of the config.
   */
  readonly computerUse?: OpenaiComputerUse | undefined;
}

/**
 * The config of an OpenAI connection, `LLM_OPENAI_*` (`_API_KEY`, `_BASE_URL`, `_PRESET`, `_ORGANIZATION`,
 * `_PROJECT`, `_API`, `_WEB_SEARCH`, `_FILE_SEARCH_STORES`, `_MODEL`, `_EMBEDDING_MODEL`,
 * `_MAX_TOKENS`, `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`, `_MAX_RETRIES`),
 * read only when a connection uses it (`.configure(LLM_OPENAI_CONFIG)`). The address, the
 * organization and the project fall back to the keys the OpenAI library reads itself
 * (`OPENAI_BASE_URL`, `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID`); the API key has no fallback.
 */
@Config(LLM_OPENAI_CONFIG, { prefix: 'LLM_OPENAI', onDemand: true })
export class LlmOpenaiConfig extends LlmConfig implements LlmOpenaiOptions {
  /** `LLM_OPENAI_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_OPENAI_BASE_URL`, or `OPENAI_BASE_URL`: the address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('OPENAI_BASE_URL')
  @Sealed()
  baseUrl: string | undefined;
  /** `LLM_OPENAI_PRESET`: a compatible provider by name, the address of its API. */
  @Field('leyyo.llm.openai.OpenaiPreset | undefined')
  @Sealed()
  preset: OpenaiPreset | undefined;
  /** `LLM_OPENAI_ORGANIZATION`, or `OPENAI_ORG_ID`: the organization. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('OPENAI_ORG_ID')
  @Sealed()
  organization: string | undefined;
  /** `LLM_OPENAI_PROJECT`, or `OPENAI_PROJECT_ID`: the project. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('OPENAI_PROJECT_ID')
  @Sealed()
  project: string | undefined;
  /** `LLM_OPENAI_API`: `chat-completions` or `responses`. */
  @Field('leyyo.llm.openai.OpenaiApi | undefined')
  @Sealed()
  api: OpenaiApi | undefined;
  /** `LLM_OPENAI_WEB_SEARCH`: the web search tool of the Responses API. */
  @Field('boolean | undefined')
  webSearch: boolean | undefined;
  /** `LLM_OPENAI_FILE_SEARCH_STORES`: the vector stores of file search, separated by `;`. */
  @Field('List<leyyo.core.PlainText> | undefined')
  fileSearchStores: string[] | undefined;
}
