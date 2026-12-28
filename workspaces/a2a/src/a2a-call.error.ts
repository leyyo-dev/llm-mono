import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * Another agent could not be called: its card could not be read, the connection failed, or it
 * answered the call with a protocol error.
 */
@ErrorDef(FQN, {
  message: 'Agent {{agent}} could not be called ({{op}})',
})
export class A2aCallError extends BaseError {}
