import { ErrorDef, GatewayTimeoutError } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * One call took longer than `timeoutMs` (or the provider's own limit). It says nothing of the
 * provider as a whole, so an optional connection is not marked down by it.
 */
@ErrorDef(FQN, {
  message: 'The call of LLM {{llm}} timed out ({{op}})',
})
export class LlmTimeoutError extends GatewayTimeoutError {}
