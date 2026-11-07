# Contributing

Leyyo monorepo of large language models (the leyyo `mon` rules). The base package `@leyyo/llm`
lives in `workspaces/base`; every driver is `@leyyo/llm-{role}` in `workspaces/{role}`. The root
`workspaces` field lists them in build order. The design and its decisions are in
`docs/design.md`, the later phases in `docs/todo.md`; `workspaces.md` lists the packages planned.
The developer tools (version, commit, publish, banner) come from the global leyyo CLI
(`npm i -g @leyyo/cli-runner`); nothing a CI runs needs it.

## Dependencies

- `@leyyo/core` comes from the registry (leyyo/common-mono publishes it). It is a peer dependency
  of every package, and a dev dependency for its own tests.
- `@leyyo/llm` is a peer dependency of every driver, linked with `"*"` as a dev dependency.
- The library of a driver is installed by that driver only and re-exported from it (`openai`,
  `anthropic`, `google`, `mistral`, `bedrock`, `ollama`).
- `@leyyo/llm-qwen` runs on the OpenAI-compatible API of DashScope and builds on
  `@leyyo/llm-openai` (`OpenAiCompatibleLlmModel`) as a peer dependency; it installs no library.
- No package reads environment variables; the application passes the options.
- There is no `llm-contracts` and no `llm-types`.
- Inside this repository packages resolve to their source through the `@leyyo/llm-mono`
  condition (tsconfig `customConditions`, Vitest `resolve.conditions`), in builds to `dist/`.

## Code

The code rules of leyyo/common-mono's `CONTRIBUTING.md` apply here as they are: English, JSDoc on
every export, `.ts` extensions in relative imports, `import type`, full strictness, no `any`,
standard TC39 decorators, `@leyyo/core` imported first.

- LLM providers are not providers in the `prv` sense (`prv.6.1`): a driver extends `LlmModel`,
  its setup `LlmSetup`; `.attach()` adds the model to the pool (`llms.get(name)`, `@InjectLlm`),
  and `LlmHost` opens and closes them with the lifecycle.
- A driver's own setup method (`.openai(...)`, `.anthropic(...)`) is required and passes the
  options of the library's client through.
- The base checks every argument before a driver sees it, fills the defaults of `.llm(...)`, runs
  the tool loop, parses structured output and handles the timeout and the caller's signal; a
  driver implements the protected methods (`complete`, `streamReply`, `embedTexts`, `check`, ...)
  and maps the errors of its library to the error classes of `@leyyo/llm` in `errorClassOf`.
- A driver whose provider makes no embeddings sets `hasEmbeddings` to `false` (Anthropic).
- When the application has imported `@leyyo/app-infra`, `LlmHost` registers a non-critical health
  check per model (`llm-<name>`, running `ping()`) and attaches `llmMetrics`
  (`llm_operations_total{connection, op, result}`, `llm_operation_duration_seconds{connection,
op}`, `llm_tokens_total{connection, model, kind}`); labels never hold a prompt or an answer
  (`inf.4.3`). The package never loads it itself.
- Every package registers itself with `packageGuard` in `src/guard.ts`, the first import of its
  `index.ts`.
- Error and literal texts live in `src/assets/i18n/en.json` (the leyyo `txt` rule); a test checks
  them.

## Tests

- Vitest; tests live in each package's `test/` folder as `*.test.ts`, with hierarchical ids.
- Test runs are quiet: console output shows only for failing tests.
- The memory implementation of the base (`prv.6.8`) is `MemoryLlmModel`; the shared suite of
  `@leyyo/llm/testing` (`llmSuite`) runs against it, and every driver runs it too when its
  credentials or address are set. Every driver also has offline tests on a fake HTTP server.
  | Variable                       | Value                                                              |
  | ------------------------------ | ------------------------------------------------------------------ |
  | `OPENAI_API_KEY`, `OPENAI_URL` | OpenAI, or a compatible server (`http://localhost:11434/v1`)       |
  | `OPENAI_MODEL`                 | the chat model, `gpt-5-mini` by default                            |
  | `DASHSCOPE_API_KEY`            | Qwen on Model Studio (international)                               |
  | `ANTHROPIC_API_KEY`            | Anthropic; `ANTHROPIC_MODEL`                                       |
  | `GEMINI_API_KEY`               | the Gemini API; `GOOGLE_MODEL`, `GOOGLE_EMBEDDING_MODEL`           |
  | `MISTRAL_API_KEY`              | Mistral; `MISTRAL_MODEL`, `MISTRAL_EMBEDDING_MODEL`                |
  | `BEDROCK_REGION`               | Bedrock, AWS credentials from the environment; `BEDROCK_MODEL`     |
  | `OLLAMA_URL`                   | `http://localhost:11434`; `OLLAMA_MODEL`, `OLLAMA_EMBEDDING_MODEL` |
- A local run, in a throwaway container: `ollama/ollama` with `qwen2.5:1.5b` and `all-minilm`
  (`ollama pull`); it serves the Ollama driver and, at `/v1`, the OpenAI driver.

## Before committing

`npm run check` must pass. Every commit raises the version, the same in every workspace:
`leyyo commit "<message>"` raises the build number when needed. The pre-commit hook
(`leyyo guard`) refuses a commit whose version is not greater than the one in `HEAD`.
