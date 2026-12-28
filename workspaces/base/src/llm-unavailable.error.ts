import { ErrorDef, ServiceUnavailableError } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The provider could not be reached, the connection broke or it is overloaded; retrying later may
 * help. An optional connection is marked down by it.
 */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} is unavailable ({{op}})',
})
export class LlmUnavailableError extends ServiceUnavailableError {}
