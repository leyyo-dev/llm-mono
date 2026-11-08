import './guard.ts';

export {
  LLM_BEDROCK_CONFIG,
  LlmBedrockConfig,
  type LlmBedrockOptions,
} from './config/bedrock.config.ts';
export { LlmBedrock, LlmBedrockSetup } from './bedrock.ts';
// The only Bedrock runtime client library of the process; applications import it from here.
export * as bedrock from '@aws-sdk/client-bedrock-runtime';
