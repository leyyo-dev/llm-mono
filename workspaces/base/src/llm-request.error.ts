import { BaseError, ErrorDef } from '@leyyo/core';

/**
 * The call is wrong for the provider: an unknown model, a prompt longer than the model's context,
 * a tool or a schema the model does not take.
 */
@ErrorDef({
  message: 'LLM {{llm}} could not run the call ({{op}})',
  fqn: 'leyyo.llm.LlmRequestError',
})
export class LlmRequestError extends BaseError {}
