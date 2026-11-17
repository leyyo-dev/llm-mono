import { Alias, Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';

/** The FQN of `LlmBedrockConfig`, its token in `.configure(...)`. */
export const LLM_BEDROCK_CONFIG = 'leyyo.llm.bedrock.LlmBedrockConfig';

/**
 * The options of a Bedrock connection: those of every driver, the region and the credentials.
 * Credentials left out come from the default chain of the AWS SDK (environment, profile, web
 * identity, container and instance roles); a credential provider goes into `.native(...)`.
 */
export interface LlmBedrockOptions extends LlmOptions {
  /** The region of Bedrock, e.g. `eu-central-1`. */
  readonly region?: string | undefined;
  /** Another endpoint of the Bedrock runtime (a VPC endpoint, a fake server of the tests). */
  readonly endpoint?: string | undefined;
  /** The access key id; with `secretAccessKey`. */
  readonly accessKeyId?: string | undefined;
  /** The secret access key; with `accessKeyId`. */
  readonly secretAccessKey?: string | undefined;
  /** The session token of temporary credentials. */
  readonly sessionToken?: string | undefined;
  /** A Bedrock API key, sent as a bearer token instead of signing with credentials. */
  readonly apiKey?: string | undefined;
}

/**
 * The config of a Bedrock connection, `LLM_BEDROCK_*` (`_REGION`, `_ENDPOINT`, `_ACCESS_KEY_ID`,
 * `_SECRET_ACCESS_KEY`, `_SESSION_TOKEN`, `_API_KEY`, `_MODEL`, `_EMBEDDING_MODEL`, `_MAX_TOKENS`,
 * `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`, `_MAX_RETRIES`), read only when a
 * connection uses it (`.configure(LLM_BEDROCK_CONFIG)`). The region and the endpoint fall back to
 * the keys the AWS SDK reads itself (`AWS_REGION`, `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`); the
 * credentials and the API key are secrets and have no fallback.
 */
@Config(LLM_BEDROCK_CONFIG, { prefix: 'LLM_BEDROCK', onDemand: true })
export class LlmBedrockConfig extends LlmConfig implements LlmBedrockOptions {
  /** `LLM_BEDROCK_REGION`, or `AWS_REGION`: the region. */
  @Field('leyyo.core.PlainText | undefined') @Alias('AWS_REGION') @Sealed() region:
    string | undefined;
  /** `LLM_BEDROCK_ENDPOINT`, or `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`: another endpoint. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('AWS_ENDPOINT_URL_BEDROCK_RUNTIME')
  @Sealed()
  endpoint: string | undefined;
  /** `LLM_BEDROCK_ACCESS_KEY_ID`: the access key id. */
  @Field('leyyo.core.PlainText | undefined') @Secret() @Sealed() accessKeyId: string | undefined;
  /** `LLM_BEDROCK_SECRET_ACCESS_KEY`: the secret access key. */
  @Field('leyyo.core.PlainText | undefined') @Secret() @Sealed() secretAccessKey:
    string | undefined;
  /** `LLM_BEDROCK_SESSION_TOKEN`: the session token. */
  @Field('leyyo.core.PlainText | undefined') @Secret() @Sealed() sessionToken: string | undefined;
  /** `LLM_BEDROCK_API_KEY`: a Bedrock API key. */
  @Field('leyyo.core.PlainText | undefined') @Secret() @Sealed() apiKey: string | undefined;
}
