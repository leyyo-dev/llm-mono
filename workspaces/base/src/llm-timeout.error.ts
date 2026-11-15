import { ErrorDef, GatewayTimeoutError } from '@leyyo/core';

/**
 * One call took longer than `timeoutMs` (or the provider's own limit). It says nothing of the
 * provider as a whole, so an optional connection is not marked down by it.
 */
@ErrorDef({
  message: 'The call of LLM {{llm}} timed out ({{op}})',
  fqn: 'leyyo.llm.LlmTimeoutError',
})
export class LlmTimeoutError extends GatewayTimeoutError {}
