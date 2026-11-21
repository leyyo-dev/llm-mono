// leyyo-define:literal
const ITEMS = ['stop', 'length', 'tool-calls', 'content-filter', 'other'] as const;
/**
 * Why the model stopped answering: it was done (`stop`, also at a stop sequence), it reached
 * `maxTokens` (`length`), it called tools (`tool-calls`), the provider's safety filter cut the
 * answer (`content-filter`), or another reason of the provider (`other`).
 */
export type LlmFinish = (typeof ITEMS)[number];
/** Every value of `LlmFinish`. */
export const LlmFinishItems: readonly [LlmFinish, ...LlmFinish[]] = ITEMS;
