/**
 * The Anthropic library the driver uses, for applications that need it:
 * `import { anthropic } from '@leyyo/llm-anthropic/sdk'`. Kept out of the main entry, so importing the
 * driver loads no library; the driver loads it when a connection opens.
 */
export * as anthropic from '@anthropic-ai/sdk';
