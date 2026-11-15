import { BaseError, ErrorDef } from '@leyyo/core';

/** Any other failure of the provider or its library. */
@ErrorDef({
  message: 'LLM {{llm}} failed ({{op}})',
  fqn: 'leyyo.llm.LlmProviderError',
})
export class LlmProviderError extends BaseError {}
