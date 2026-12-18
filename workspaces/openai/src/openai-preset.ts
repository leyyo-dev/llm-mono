// leyyo-define:literal
const ITEMS = ['deepseek', 'groq', 'openrouter', 'together', 'xai'] as const;
/**
 * A provider with the OpenAI Chat Completions API that `@leyyo/llm-openai` knows by name: its
 * `preset` gives the address of the API, so only the key and the model are left to set.
 */
export type OpenaiPreset = (typeof ITEMS)[number];
/** Every value of `OpenaiPreset`. */
export const OpenaiPresetItems: readonly [OpenaiPreset, ...OpenaiPreset[]] = ITEMS;
