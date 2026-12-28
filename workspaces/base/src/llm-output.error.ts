import { BadGatewayError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The answer asked for structured output is not JSON, or (for a zod schema) not JSON of the
 * schema; the validation error is its cause then.
 */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} answered with output that is not JSON of the schema ({{op}})',
})
export class LlmOutputError extends BadGatewayError {}
