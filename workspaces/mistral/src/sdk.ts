/**
 * The Mistral library the driver uses, for applications that need it:
 * `import { mistral, mistralErrors } from '@leyyo/llm-mistral/sdk'`. Kept out of the main entry,
 * so importing the driver loads no library; the driver loads it when a connection opens.
 */
export * as mistral from '@mistralai/mistralai';
export * as mistralErrors from '@mistralai/mistralai/models/errors';
