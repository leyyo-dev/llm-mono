import { Alias, Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';
import { gcpCredentials, type GcpCredentialsOptions } from '@leyyo/cloud-gcp';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmGoogleConfig`, its token in `.configure(...)`. */
export const LLM_GOOGLE_CONFIG = FQN.of('LlmGoogleConfig');

/**
 * The options of a Google connection: those of every driver, and the Gemini API (`apiKey`) or
 * Vertex AI (`isVertex`, `project`, `location`; an `apiKey` there is the express mode). On Vertex
 * AI the credential options of `@leyyo/cloud-gcp` (`credentialsJson`, `impersonateServiceAccount`)
 * log in instead of Application Default Credentials; its `projectId` is the project of the
 * credentials, `project` when missing.
 */
export interface LlmGoogleOptions extends LlmOptions, GcpCredentialsOptions {
  /** The API key of the Gemini API, or of Vertex AI's express mode. */
  readonly apiKey?: string | undefined;
  /** Whether the calls go to Vertex AI instead of the Gemini API; `false` when missing. */
  readonly isVertex?: boolean | undefined;
  /** The Google Cloud project of Vertex AI. */
  readonly project?: string | undefined;
  /** The location of Vertex AI, e.g. `europe-west4`; `global` when missing. */
  readonly location?: string | undefined;
  /** Another address of the API (a proxy, a fake server of the tests). */
  readonly baseUrl?: string | undefined;
}

/**
 * The config of a Google connection, `LLM_GOOGLE_*` (`_API_KEY`, `_IS_VERTEX`, `_PROJECT`,
 * `_LOCATION`, `_BASE_URL`, `_MODEL`, `_EMBEDDING_MODEL`, `_MAX_TOKENS`, `_TIMEOUT_MS`,
 * `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`, `_MAX_RETRIES`), read only when a connection uses
 * it (`.configure(LLM_GOOGLE_CONFIG)`). The Vertex AI fields fall back to the keys the Google Gen
 * AI library reads itself (`GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT`,
 * `GOOGLE_CLOUD_LOCATION`); the API key has no fallback. The credential fields come from
 * `@leyyo/cloud-gcp`: `LLM_GOOGLE_CREDENTIALS_JSON`, `_IMPERSONATE_SERVICE_ACCOUNT` and
 * `_PROJECT_ID` (or `GOOGLE_CLOUD_PROJECT`), the project of the credentials.
 */
@Config(LLM_GOOGLE_CONFIG, { prefix: 'LLM_GOOGLE', onDemand: true })
export class LlmGoogleConfig
  extends gcpCredentials.fieldsOf(LlmConfig)
  implements LlmGoogleOptions
{
  /** `LLM_GOOGLE_API_KEY`: the API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_GOOGLE_IS_VERTEX`, or `GOOGLE_GENAI_USE_VERTEXAI`: the calls go to Vertex AI. */
  @Field('boolean | undefined')
  @Alias('GOOGLE_GENAI_USE_VERTEXAI')
  @Sealed()
  isVertex: boolean | undefined;
  /** `LLM_GOOGLE_PROJECT`, or `GOOGLE_CLOUD_PROJECT`: the project of Vertex AI. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('GOOGLE_CLOUD_PROJECT')
  @Sealed()
  project: string | undefined;
  /** `LLM_GOOGLE_LOCATION`, or `GOOGLE_CLOUD_LOCATION`: the location of Vertex AI. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('GOOGLE_CLOUD_LOCATION')
  @Sealed()
  location: string | undefined;
  /** `LLM_GOOGLE_BASE_URL`: another address of the API. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
}
