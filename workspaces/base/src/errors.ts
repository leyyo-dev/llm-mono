import {
  BadGatewayError,
  BaseError,
  ErrorDef,
  GatewayTimeoutError,
  ServiceUnavailableError,
  TooManyRequestsError,
} from '@leyyo/core';

/**
 * The provider could not be reached, the connection broke or it is overloaded; retrying later may
 * help. An optional connection is marked down by it.
 */
@ErrorDef({
  message: 'LLM {{llm}} is unavailable ({{op}})',
  fqn: 'leyyo.llm.LlmUnavailableError',
})
export class LlmUnavailableError extends ServiceUnavailableError {}

/**
 * One call took longer than `timeoutMs` (or the provider's own limit). It says nothing of the
 * provider as a whole, so an optional connection is not marked down by it.
 */
@ErrorDef({
  message: 'The call of LLM {{llm}} timed out ({{op}})',
  fqn: 'leyyo.llm.LlmTimeoutError',
})
export class LlmTimeoutError extends GatewayTimeoutError {}

/**
 * The provider refused the credentials, or they have no right to the model. A mistake of the
 * setup, not an outage: it has no HTTP status of its own and does not mark a connection down.
 */
@ErrorDef({
  message: 'LLM {{llm}} refused the credentials ({{op}})',
  fqn: 'leyyo.llm.LlmAuthenticationError',
})
export class LlmAuthenticationError extends BaseError {}

/**
 * A rate limit or a quota of the provider stopped the call; retrying later may help. When the
 * provider says when (`Retry-After`, `retry-after-ms`), `retryAfterMs` of its params holds it.
 */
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
  | typeof LlmTimeoutError
  | typeof LlmAuthenticationError
  | typeof LlmQuotaError
  | typeof LlmRequestError
  | typeof LlmProviderError;
