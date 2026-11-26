import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './namespace.ts';

/** Any other failure of the provider or its library. */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} failed ({{op}})',
})
export class LlmProviderError extends BaseError {}
