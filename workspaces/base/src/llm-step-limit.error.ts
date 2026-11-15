import { BaseError, ErrorDef } from '@leyyo/core';

/** The tool loop of `run` reached its step limit while the model still called tools. */
@ErrorDef({
  message: 'LLM {{llm}} still called tools after {{maxSteps}} steps',
  fqn: 'leyyo.llm.LlmStepLimitError',
})
export class LlmStepLimitError extends BaseError {}
