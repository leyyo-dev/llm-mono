import './guard.ts';

export {
  LLM_OLLAMA_CONFIG,
  LlmOllamaConfig,
  type LlmOllamaOptions,
} from './config/ollama.config.ts';
export { LlmOllama, LlmOllamaSetup } from './ollama.ts';
// The only Ollama client library of the process; applications import it from here.
export * as ollama from 'ollama';
