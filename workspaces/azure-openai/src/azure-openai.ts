import type { HookSet } from '@leyyo/core';
import type { LlmHook, LlmSettings, LlmTransport } from '@leyyo/llm';
import { LlmOpenai, LlmOpenaiSetup } from '@leyyo/llm-openai';
import type { openai } from '@leyyo/llm-openai/sdk';
import { LlmAzureOpenaiConfig, type LlmAzureOpenaiOptions } from './config/azure-openai.config.ts';

/**
 * The setup of `LlmAzureOpenai`: `.configure(...)`, `.native(...)` with the options of the
 * `AzureOpenAI` client (`azureADTokenProvider` for Microsoft Entra ID, `maxRetries`, `fetch`, ...;
 * the fields of the options win), `.attach()`.
 */
export class LlmAzureOpenaiSetup extends LlmOpenaiSetup<
  LlmAzureOpenai,
  LlmAzureOpenaiOptions,
  openai.AzureClientOptions
> {}

/**
 * The OpenAI models of an Azure OpenAI resource:
 * `LlmAzureOpenai.create().configure(LLM_AZURE_OPENAI_CONFIG).attach()` reads `LLM_AZURE_OPENAI_*`,
 * `.configure({ endpoint, apiKey, apiVersion: '2025-04-01-preview', model: 'gpt-5-mini' })` takes
 * the options. It is the OpenAI driver on the `AzureOpenAI` client: the same Chat Completions API,
 * with the API version in every request and the deployment in the path (`deployment`, or the
 * model of the call). The client reads no environment variable itself: the endpoint, the API
 * version and the key come from the options or `.native(...)`, and a missing API version or
 * credential stops `connect`.
 */
export class LlmAzureOpenai extends LlmOpenai<LlmAzureOpenaiOptions> {
  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: LlmAzureOpenaiOptions): readonly LlmTransport[] {
    const address =
      options.baseUrl ??
      options.endpoint ??
      this.nativeOption('baseURL') ??
      this.nativeOption('endpoint');
    return typeof address === 'string' ? [{ address }] : [];
  }

  /** The setup of an Azure OpenAI model. */
  static override create(name?: string): LlmAzureOpenaiSetup {
    return new LlmAzureOpenaiSetup(
      name,
      (settings, n, library, hooks) => new LlmAzureOpenai(n, settings, library, hooks),
      LlmAzureOpenaiConfig,
      'LlmAzureOpenai',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmAzureOpenaiOptions, LlmAzureOpenaiOptions>,
    library: openai.AzureClientOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('azure-openai', name, settings, library, hooks);
  }

  protected override clientOf(options: LlmAzureOpenaiOptions, sdk: typeof openai): openai.OpenAI {
    const { apiKey, baseUrl, endpoint, apiVersion, deployment, organization, project, maxRetries } =
      options;
    const library = this.libraryOptionsOf<openai.AzureClientOptions>(
      {
        apiKey,
        baseURL: baseUrl,
        endpoint: baseUrl === undefined ? endpoint : undefined,
        apiVersion,
        deployment,
        organization,
        project,
        maxRetries,
      },
      { organization: null, project: null },
    );
    // Empty values keep the client from reading AZURE_OPENAI_API_KEY, OPENAI_API_VERSION and
    // OPENAI_BASE_URL; AZURE_OPENAI_ENDPOINT is read only without an endpoint and a baseURL.
    return new sdk.AzureOpenAI({
      ...library,
      apiKey: library.apiKey ?? '',
      apiVersion: library.apiVersion ?? '',
      ...(library.baseURL == null ? { baseURL: '' } : {}),
    });
  }
}
