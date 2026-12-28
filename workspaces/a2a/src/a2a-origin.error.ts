import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The card of an agent sends its calls to another origin than the one it was read from. The card is
 * the agent's own word, so the credentials and the input do not follow it there unless
 * `allowedOrigins` names the origin.
 */
@ErrorDef(FQN, {
  message: 'The card of an agent at {{origin}} names an address of {{target}}',
})
export class A2aOriginError extends BaseError {}
