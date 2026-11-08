import './guard.ts';

export {
  LLM_ANTHROPIC_CONFIG,
  LlmAnthropicConfig,
  type LlmAnthropicOptions,
} from './config/anthropic.config.ts';
export { LlmAnthropic, LlmAnthropicSetup } from './anthropic.ts';
// The only Anthropic client of the process; applications import it from here.
export * as anthropic from '@anthropic-ai/sdk';
