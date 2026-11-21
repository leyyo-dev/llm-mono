// leyyo-define:literal
const ITEMS = ['chat-completions', 'responses'] as const;
/**
 * The API of OpenAI a connection talks to: Chat Completions (`chat-completions`), which the
 * compatible servers share, or Responses (`responses`), OpenAI's own, with its built-in tools.
 */
export type OpenaiApi = (typeof ITEMS)[number];
/** Every value of `OpenaiApi`. */
export const OpenaiApiItems: readonly [OpenaiApi, ...OpenaiApi[]] = ITEMS;
