import { BadGatewayError, ErrorDef } from '@leyyo/core';

/**
 * The answer asked for structured output is not JSON, or (for a zod schema) not JSON of the
 * schema; the validation error is its cause then.
 */
@ErrorDef({
  message: 'LLM {{llm}} answered with output that is not JSON of the schema ({{op}})',
  fqn: 'leyyo.llm.LlmOutputError',
})
export class LlmOutputError extends BadGatewayError {}
