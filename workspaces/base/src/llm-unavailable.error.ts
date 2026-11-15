import { ErrorDef, ServiceUnavailableError } from '@leyyo/core';

/**
 * The provider could not be reached, the connection broke or it is overloaded; retrying later may
 * help. An optional connection is marked down by it.
 */
@ErrorDef({
  message: 'LLM {{llm}} is unavailable ({{op}})',
  fqn: 'leyyo.llm.LlmUnavailableError',
})
export class LlmUnavailableError extends ServiceUnavailableError {}
