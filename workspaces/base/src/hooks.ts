import { HookSet, type SourceHook } from '@leyyo/core';

/**
 * The hook of the LLM connections (`docs/hooks.md` of leyyo/common-mono): `opened` when a
 * connection opened, `closed` when it closed. Attached with `llms.hook(...)`.
 */
export type LlmHook = SourceHook;

/** The hooks attached to `llms`; the base calls them, the pool attaches them. */
export const llmHooks: HookSet<LlmHook> = new HookSet<LlmHook>('llm', '@leyyo/llm');
