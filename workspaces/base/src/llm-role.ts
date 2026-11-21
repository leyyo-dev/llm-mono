// leyyo-define:literal
const ITEMS = ['user', 'assistant', 'tool'] as const;
/**
 * Who a message of a chat is from: the `user`, the `assistant` (the model) or a `tool` with the
 * results of the tools the model called. The system prompt is the `system` of the request.
 */
export type LlmRole = (typeof ITEMS)[number];
/** Every value of `LlmRole`. */
export const LlmRoleItems: readonly [LlmRole, ...LlmRole[]] = ITEMS;
