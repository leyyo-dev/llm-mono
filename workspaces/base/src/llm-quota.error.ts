import { ErrorDef, TooManyRequestsError } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * A rate limit or a quota of the provider stopped the call; retrying later may help. When the
 * provider says when (`Retry-After`, `retry-after-ms`), `retryAfterMs` of its params holds it.
 */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} refused the call: a limit was reached ({{op}})',
})
export class LlmQuotaError extends TooManyRequestsError {}
