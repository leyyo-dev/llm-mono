// leyyo-define:literal
const ITEMS = ['auto', 'none', 'required'] as const;
/**
 * Whether the model calls tools: when it decides (`auto`), never (`none`) or at least one
 * (`required`). `{ name }` in `toolChoice` makes it call that tool.
 */
export type LlmToolMode = (typeof ITEMS)[number];
/** Every value of `LlmToolMode`. */
export const LlmToolModeItems: readonly [LlmToolMode, ...LlmToolMode[]] = ITEMS;
