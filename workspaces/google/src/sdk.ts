/**
 * The Google Gen AI library the driver uses, for applications that need it:
 * `import { genai } from '@leyyo/llm-google/sdk'`. Kept out of the main entry, so importing the
 * driver loads no library; the driver loads it when a connection opens.
 */
export * as genai from '@google/genai';
