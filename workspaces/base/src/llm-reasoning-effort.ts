// leyyo-define:literal
const ITEMS = ['low', 'medium', 'high'] as const;
/**
 * How hard a reasoning model thinks before it answers: briefly (`low`), the provider's middle
 * (`medium`) or at length (`high`). A provider that takes a budget of tokens instead gets the
 * budget of the effort (`LLM_REASONING_BUDGETS`).
 */
export type LlmReasoningEffort = (typeof ITEMS)[number];
/** Every value of `LlmReasoningEffort`. */
export const LlmReasoningEffortItems: readonly [LlmReasoningEffort, ...LlmReasoningEffort[]] =
  ITEMS;
