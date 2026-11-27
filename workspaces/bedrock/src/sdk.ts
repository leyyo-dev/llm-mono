/**
 * The Bedrock runtime client of the AWS SDK the driver uses, for applications that need it:
 * `import { bedrock } from '@leyyo/llm-bedrock/sdk'`. Kept out of the main entry, so importing the
 * driver loads no library; the driver loads it when a connection opens.
 */
export * as bedrock from '@aws-sdk/client-bedrock-runtime';
