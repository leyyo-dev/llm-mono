import './guard.ts';

export {
  AnthropicLlmModel,
  AnthropicLlmSetup,
  type AnthropicLlmSetupOptions,
} from './anthropic.ts';
// The only Anthropic client of the process; applications import it from here.
export * as anthropic from '@anthropic-ai/sdk';
