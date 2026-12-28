import { Alias, Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig } from '@leyyo/llm';
import type { LlmOpenaiOptions, OpenaiApi } from '@leyyo/llm-openai';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmAzureOpenaiConfig`, its token in `.configure(...)`. */
export const LLM_AZURE_OPENAI_CONFIG = FQN.of('LlmAzureOpenaiConfig');

/**
 * The options of an Azure OpenAI connection: those of OpenAI's protocol, the resource and the API
 * version. The models are the deployments of the resource; `model` names a deployment.
 */
export interface LlmAzureOpenaiOptions extends Omit<LlmOpenaiOptions, 'preset'> {
  /** The endpoint of the resource, `https://<resource>.openai.azure.com`; a `baseUrl` replaces it. */
  readonly endpoint?: string | undefined;
  /** The version of the Azure OpenAI API, e.g. `2025-04-01-preview`; required. */
  readonly apiVersion?: string | undefined;
  /** The deployment of every call; without it the model of the call names the deployment. */
  readonly deployment?: string | undefined;
}

/**
 * The config of an Azure OpenAI connection, `LLM_AZURE_OPENAI_*` (`_API_KEY`, `_ENDPOINT`,
 * `_API_VERSION`, `_DEPLOYMENT`, `_BASE_URL`, `_API`, `_MODEL`, `_EMBEDDING_MODEL`, `_MAX_TOKENS`,
 * `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`, `_MAX_RETRIES`), read only when a
 * connection uses it (`.configure(LLM_AZURE_OPENAI_CONFIG)`). Azure OpenAI only speaks OpenAI's
 * protocol, so its config is its own, never a fork of `LlmOpenaiConfig`, with no fallback to
 * `LLM_OPENAI_*` (`dsr.5.7`). The endpoint and the API version fall back to the keys the
 * `AzureOpenAI` client reads itself (`AZURE_OPENAI_ENDPOINT`, `OPENAI_API_VERSION`); the API key
 * has no fallback. Microsoft Entra ID goes into `.native({ azureADTokenProvider })`.
 */
@Config(LLM_AZURE_OPENAI_CONFIG, { prefix: 'LLM_AZURE_OPENAI', onDemand: true })
export class LlmAzureOpenaiConfig extends LlmConfig implements LlmAzureOpenaiOptions {
  /** `LLM_AZURE_OPENAI_API_KEY`: the API key of the resource. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_AZURE_OPENAI_ENDPOINT`, or `AZURE_OPENAI_ENDPOINT`: the endpoint of the resource. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('AZURE_OPENAI_ENDPOINT')
  @Sealed()
  endpoint: string | undefined;
  /** `LLM_AZURE_OPENAI_API_VERSION`, or `OPENAI_API_VERSION`: the version of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('OPENAI_API_VERSION')
  @Sealed()
  apiVersion: string | undefined;
  /** `LLM_AZURE_OPENAI_DEPLOYMENT`: the deployment of every call. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  deployment: string | undefined;
  /** `LLM_AZURE_OPENAI_BASE_URL`: another address of the API, in place of the endpoint. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
  /** `LLM_AZURE_OPENAI_API`: `chat-completions` (the default) or `responses`. */
  @Field('leyyo.llm.openai.OpenaiApi | undefined')
  @Sealed()
  api: OpenaiApi | undefined;
}
