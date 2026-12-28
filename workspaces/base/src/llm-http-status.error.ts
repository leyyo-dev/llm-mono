import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The provider answered a call of an `LlmHttpBase` driver with an HTTP error status. Never
 * thrown to the caller as it is: `mapError` turns it into the error class of its status
 * (`LlmQuotaError` for 429, ...), with this error as the cause. Params: `status`, `path`, and
 * `providerMessage` when the provider said why.
 */
@ErrorDef(FQN, {
  message: 'The provider answered HTTP {{status}} ({{path}})',
})
export class LlmHttpStatusError extends BaseError {
  /** The headers of the answer, for `Retry-After`; never logged or answered. */
  headers: Headers | undefined;
}
