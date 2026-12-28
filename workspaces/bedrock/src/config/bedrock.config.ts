import { Alias, Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig, type LlmOptions } from '@leyyo/llm';
import { awsCredentials, type AwsCredentialsOptions } from '@leyyo/cloud-aws';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmBedrockConfig`, its token in `.configure(...)`. */
export const LLM_BEDROCK_CONFIG = FQN.of('LlmBedrockConfig');

/**
 * The options of a Bedrock connection: those of every driver, the region and the credentials of
 * `@leyyo/cloud-aws` (keys and session token, a profile, a role, a web identity token file; the
 * default chain of the AWS SDK without them), the endpoint and the API key. A credential provider
 * of `.native({ credentials })` is used only when the options name none.
 */
export interface LlmBedrockOptions extends LlmOptions, AwsCredentialsOptions {
  /** Another endpoint of the Bedrock runtime (a VPC endpoint, a fake server of the tests). */
  readonly endpoint?: string | undefined;
  /** A Bedrock API key, sent as a bearer token instead of signing with credentials. */
  readonly apiKey?: string | undefined;
}

/**
 * The config of a Bedrock connection, `LLM_BEDROCK_*` (`_ENDPOINT`, `_API_KEY`, `_MODEL`,
 * `_EMBEDDING_MODEL`, `_MAX_TOKENS`, `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`,
 * `_MAX_RETRIES`, and the credential fields of `@leyyo/cloud-aws`: `_REGION` or `AWS_REGION`,
 * `_ACCESS_KEY_ID`, `_SECRET_ACCESS_KEY`, `_SESSION_TOKEN`, `_PROFILE`, `_ROLE_ARN`,
 * `_ROLE_SESSION_NAME`, `_EXTERNAL_ID`, `_WEB_IDENTITY_TOKEN_FILE`), read only when a connection
 * uses it (`.configure(LLM_BEDROCK_CONFIG)`). The endpoint falls back to
 * `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`; the keys and the API key are secrets and have no fallback.
 */
@Config(LLM_BEDROCK_CONFIG, { prefix: 'LLM_BEDROCK', onDemand: true })
export class LlmBedrockConfig
  extends awsCredentials.fieldsOf(LlmConfig)
  implements LlmBedrockOptions
{
  /** `LLM_BEDROCK_ENDPOINT`, or `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`: another endpoint. */
  @Field('leyyo.core.PlainText | undefined')
  @Alias('AWS_ENDPOINT_URL_BEDROCK_RUNTIME')
  @Sealed()
  endpoint: string | undefined;
  /** `LLM_BEDROCK_API_KEY`: a Bedrock API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
}
