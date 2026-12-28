// The literals of the package get their FQNs here (the literal files hold only their
// lists): their texts are under these FQNs, and they are `literal` stereotypes.
import { defineLiteral } from '@leyyo/core';
import { LlmConnectionScopeItems } from './llm-connection-scope.ts';
import { LlmFinishItems } from './llm-finish.ts';
import { LlmReasoningEffortItems } from './llm-reasoning-effort.ts';
import { LlmRoleItems } from './llm-role.ts';
import { LlmToolModeItems } from './llm-tool-mode.ts';
import { FQN } from './leyyo/namespace.ts';

defineLiteral(LlmConnectionScopeItems, FQN.of('LlmConnectionScope'));
defineLiteral(LlmFinishItems, FQN.of('LlmFinish'));
defineLiteral(LlmReasoningEffortItems, FQN.of('LlmReasoningEffort'));
defineLiteral(LlmRoleItems, FQN.of('LlmRole'));
defineLiteral(LlmToolModeItems, FQN.of('LlmToolMode'));
