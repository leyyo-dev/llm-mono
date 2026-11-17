# Later phases

- [1][acc] **Suites against the real providers**: not run yet for OpenAI, Qwen, Anthropic, Google,
  Mistral and Bedrock, nor for the new Azure OpenAI driver (no keys on the developer machine). Run
  them with the `LLM_{DRIVER}_*` keys of `CONTRIBUTING.md` and fix what the providers answer
  differently.
- [6][low] **`@leyyo/llm-computer`**: a workspace that drives a computer for the computer calls of
  `@leyyo/llm-openai` (`openaiComputer`): runs their actions and takes the screenshots (e.g. with
  Playwright for the `browser` environment), and gives `run` a handler for them.

- [9][nth] **More drivers**: DeepSeek, Groq, xAI and Together run through `@leyyo/llm-openai` with
  a `baseUrl` today; own packages if their differences grow. Cohere, Vertex AI's Anthropic models.

## From the notes (user, 2026-11-17)

- [12][low] `base/src/host.ts` near 34 opens with `Promise.all`, so a failed start can leave
  connects running (audit 3, 1.8).

## Docs out of date (user, 2026-11-17)

Found while writing `docs/use-cases.md`; the code is right, the docs follow it.

- [13][mid] `workspaces.md` writes `baseURL`; the config field is `baseUrl`.
- [14][mid] `docs/design.md` puts `retryAfterMs` on `LlmQuotaError` itself; it is in `e.params`.

## From the SDK list (user, 2026-11-18)

- [15][low] Add **rerank** as a capability (`hasRerank`, `rerank(query, documents)`) with Cohere,
  Voyage and Jina, and Voyage's embeddings; named presets for the OpenAI-compatible servers of [9]
  (`baseUrl` and defaults by name: Groq, Together, OpenRouter, DeepSeek, xAI).
