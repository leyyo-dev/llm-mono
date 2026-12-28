import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The call is wrong for the provider: an unknown model, a prompt longer than the model's context,
 * a tool or a schema the model does not take.
 */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} could not run the call ({{op}})',
})
export class LlmRequestError extends BaseError {}
