import {
  BadGatewayError,
  BaseError,
  ErrorDef,
  ServiceUnavailableError,
  TooManyRequestsError,
} from '@leyyo/core';

/**
 * The provider could not be reached, the connection broke, it is overloaded or the call timed
 * out; retrying later may help.
 */
@ErrorDef({
  message: 'LLM {{llm}} is unavailable ({{op}})',
  fqn: 'leyyo.llm.LlmUnavailableError',
})
export class LlmUnavailableError extends ServiceUnavailableError {}

/** The provider refused the credentials, or they have no right to the model. */
@ErrorDef({
  message: 'LLM {{llm}} refused the credentials ({{op}})',
  fqn: 'leyyo.llm.LlmAuthenticationError',
})
export class LlmAuthenticationError extends ServiceUnavailableError {}

/** A rate limit or a quota of the provider stopped the call; retrying later may help. */
@ErrorDef({
  message: 'LLM {{llm}} refused the call: a limit was reached ({{op}})',
  fqn: 'leyyo.llm.LlmQuotaError',
})
export class LlmQuotaError extends TooManyRequestsError {}

/**
 * The call is wrong for the provider: an unknown model, a prompt longer than the model's context,
 * a tool or a schema the model does not take.
 */
@ErrorDef({
  message: 'LLM {{llm}} could not run the call ({{op}})',
  fqn: 'leyyo.llm.LlmRequestError',
})
export class LlmRequestError extends BaseError {}

/**
 * The answer asked for structured output is not JSON, or (for a zod schema) not JSON of the
 * schema; the validation error is its cause then.
 */
@ErrorDef({
  message: 'LLM {{llm}} answered with output that is not JSON of the schema ({{op}})',
  fqn: 'leyyo.llm.LlmOutputError',
})
export class LlmOutputError extends BadGatewayError {}

/** The tool loop of `run` reached its step limit while the model still called tools. */
@ErrorDef({
  message: 'LLM {{llm}} still called tools after {{maxSteps}} steps',
  fqn: 'leyyo.llm.LlmStepLimitError',
})
export class LlmStepLimitError extends BaseError {}

/** The caller aborted the call through its signal. */
@ErrorDef({
  message: 'The call of LLM {{llm}} was cancelled ({{op}})',
  fqn: 'leyyo.llm.LlmCancelledError',
})
export class LlmCancelledError extends BaseError {}

/** Any other failure of the provider or its library. */
@ErrorDef({
  message: 'LLM {{llm}} failed ({{op}})',
  fqn: 'leyyo.llm.LlmProviderError',
})
export class LlmProviderError extends BaseError {}

/** One of the error classes a driver maps the errors of its library to. */
export type LlmErrorClass =
  | typeof LlmUnavailableError
  | typeof LlmAuthenticationError
  | typeof LlmQuotaError
  | typeof LlmRequestError
  | typeof LlmProviderError;
