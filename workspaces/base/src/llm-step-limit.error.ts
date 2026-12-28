import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/** The tool loop of `run` reached its step limit while the model still called tools. */
@ErrorDef(FQN, {
  message: 'LLM {{llm}} still called tools after {{maxSteps}} steps',
})
export class LlmStepLimitError extends BaseError {}
