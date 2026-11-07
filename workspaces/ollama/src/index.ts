import './guard.ts';

export { OllamaLlmModel, OllamaLlmSetup, type OllamaLlmSetupOptions } from './ollama.ts';
// The only Ollama client library of the process; applications import it from here.
export * as ollama from 'ollama';
