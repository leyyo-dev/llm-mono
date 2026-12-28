import { BaseError, ErrorDef } from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/**
 * The task of another agent ended without completing: it was rejected, failed or canceled. Its
 * params carry the state and, when the agent sent one, the name and message of its error.
 */
@ErrorDef(FQN, {
  message: 'Agent {{agent}} did not complete the skill {{skill}} ({{state}})',
})
export class A2aTaskError extends BaseError {}
