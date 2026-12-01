// The literals of the package get their FQNs here (the literal files hold only their
// lists): their texts are under these FQNs, and they are `literal` stereotypes.
import { defineLiteral } from '@leyyo/core';
import { LlmConnectionScopeItems } from './llm-connection-scope.ts';
import { LlmFinishItems } from './llm-finish.ts';
import { LlmReasoningEffortItems } from './llm-reasoning-effort.ts';
import { LlmRoleItems } from './llm-role.ts';
import { LlmToolModeItems } from './llm-tool-mode.ts';

defineLiteral(LlmConnectionScopeItems, 'leyyo.llm.LlmConnectionScope');
defineLiteral(LlmFinishItems, 'leyyo.llm.LlmFinish');
defineLiteral(LlmReasoningEffortItems, 'leyyo.llm.LlmReasoningEffort');
defineLiteral(LlmRoleItems, 'leyyo.llm.LlmRole');
defineLiteral(LlmToolModeItems, 'leyyo.llm.LlmToolMode');
