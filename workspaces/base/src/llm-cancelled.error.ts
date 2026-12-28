import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/** The caller aborted the call through its signal. */
@ErrorDef(FQN, {
  message: 'The call of LLM {{llm}} was cancelled ({{op}})',
})
export class LlmCancelledError extends BaseError {}
