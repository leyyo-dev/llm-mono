import './guard.ts';

export { BedrockLlmModel, BedrockLlmSetup, type BedrockLlmSetupOptions } from './bedrock.ts';
// The only Bedrock runtime client library of the process; applications import it from here.
export * as bedrock from '@aws-sdk/client-bedrock-runtime';
