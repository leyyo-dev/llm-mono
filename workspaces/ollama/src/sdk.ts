/**
 * The Ollama library the driver uses, for applications that need it:
 * `import { ollama } from '@leyyo/llm-ollama/sdk'`. Kept out of the main entry, so importing the
 * driver loads no library; the driver loads it when a connection opens.
 */
export * as ollama from 'ollama';
