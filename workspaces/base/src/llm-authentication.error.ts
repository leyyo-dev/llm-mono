import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The provider refused the credentials, or they have no right to the model. A mistake of the
 * setup, not an outage: it has no HTTP status of its own and does not mark a connection down.
 */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} refused the credentials ({{op}})',
})
export class LlmAuthenticationError extends BaseError {}
