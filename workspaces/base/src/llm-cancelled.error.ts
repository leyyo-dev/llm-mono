import { BaseError, ErrorDef } from '@leyyo/core';

/** The caller aborted the call through its signal. */
@ErrorDef({
  message: 'The call of LLM {{llm}} was cancelled ({{op}})',
  fqn: 'leyyo.llm.LlmCancelledError',
})
export class LlmCancelledError extends BaseError {}
