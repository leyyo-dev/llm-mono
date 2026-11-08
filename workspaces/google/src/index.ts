import './guard.ts';

export {
  LLM_GOOGLE_CONFIG,
  LlmGoogleConfig,
  type LlmGoogleOptions,
} from './config/google.config.ts';
export { LlmGoogle, LlmGoogleSetup } from './google.ts';
// The only Google Gen AI client of the process; applications import it from here.
export * as genai from '@google/genai';
