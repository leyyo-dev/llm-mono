# Contributing

Leyyo monorepo of large language models (the leyyo `mon` rules). The base package `@leyyo/llm`
lives in `workspaces/base`; every driver is `@leyyo/llm-{role}` in `workspaces/{role}`. The root
`workspaces` field lists them in build order. The design and its decisions are in
`docs/design.md`, the later phases in `docs/todo.md` of leyyo/common-mono; `workspaces.md` lists the packages planned.
The developer tools (version, commit, publish, banner) come from the global leyyo CLI
(`npm i -g @leyyo/cli-runner`); nothing a CI runs needs it.

## Dependencies

- `@leyyo/core` comes from the registry (leyyo/common-mono publishes it). It is a peer dependency
  of every package, and a dev dependency for its own tests.
- `@leyyo/llm` is a peer dependency of every driver, linked with `"*"` as a dev dependency.
- `@leyyo/rule-zod` is a peer dependency of `@leyyo/llm` (and a dev dependency for its tests): the
  base turns zod schemas into JSON Schema and validates with it. `z` and `validator` come from it,
  never from `zod`.
- The library of a driver is installed by that driver only and re-exported only from its `/sdk`
  entry (`openai`, `anthropic`, `genai`, `mistral` and `mistralErrors`, `bedrock`, `ollama`),
  never from its main entry: a connection opens on its first call (`dsr.3.8`, direction
  `outbound`; `eager`, `LLM_{DRIVER}_EAGER`, `LLM_EAGER` open it at start), and the driver loads
  its library there with `await import(...)` through its `src/{driver}-library.ts`. A driver's
  `static defaultEager` stays `false`; only `LlmMemory`, which opens nothing real, sets `true`.
- `@leyyo/llm-qwen` (DashScope) and `@leyyo/llm-azure-openai` (an Azure OpenAI resource) speak
  OpenAI's protocol and build on `@leyyo/llm-openai` as a peer dependency (`LlmQwen` and
  `LlmAzureOpenai` extend `LlmOpenai`); they install no library. Each has its own config, never a
  fork of `LlmOpenaiConfig`, with no fallback to `LLM_OPENAI_*` (`dsr.5.7`).
- No package reads `process.env` itself; a driver's config class (`LLM_{DRIVER}_*`, on demand) is
  read by the config engine when a connection uses it, and the options of code need none. A
  driver gives its library every value explicitly, so the library reads no variable of its own.
- The fields of a config class that say where and as whom a driver calls its provider (API keys
  and other credentials, base URLs, endpoints, regions, projects, organizations, deployments, the
  API) are `@Sealed()` (`dsr.9.1`): they never change while running. The models, the token limit,
  timeouts, retries and the tools of a call (`webSearch`, `fileSearchStores`) stay open. Each
  driver's test lists its sealed fields.
- The adapters `@leyyo/llm-langchain` and `@leyyo/llm-ai-sdk` take `@leyyo/llm` and the
  framework (`@langchain/core`, `@ai-sdk/provider`) as peer dependencies; they wrap any `LlmBase`
  and refuse with a `DeveloperError` what they cannot map.
- There is no `llm-contracts` and no `llm-types`.
- Inside this repository packages resolve to their source through the `@leyyo/llm-mono`
  condition (tsconfig `customConditions`, Vitest `resolve.conditions`), in builds to `dist/`.

## Code

The code rules of leyyo/common-mono's `CONTRIBUTING.md` apply here as they are: English, JSDoc on
every export, `.ts` extensions in relative imports, `import type`, full strictness, no `any`,
standard TC39 decorators, `@leyyo/core` imported first.

- LLM providers are data sources (the leyyo `dsr` rule), not providers (`prv.6.1`): a driver
  `Llm{Driver}` extends `LlmBase`, its setup `Llm{Driver}Setup` extends `LlmSetup`
  (`.configure(...)`, `.native(...)`, `.attach()`); its options `Llm{Driver}Options` extend
  `LlmOptions`, its config `Llm{Driver}Config` (`LLM_{DRIVER}_*`, token `LLM_{DRIVER}_CONFIG`)
  extends `LlmConfig`, API keys and AWS secrets `@Secret()`, the library's own non-secret
  variables as aliases. `.attach()` adds the connection to the pool (`llms.get(name)`, `main` by
  default, `@InjectLlm`), and `LlmHost` registers them with `connections` of `@leyyo/core` at
  bootstrap (reading every config), opens the eager ones and closes all at shutdown.
- A driver builds its client in `open()` from `this.resolved()` and `libraryOptionsOf(own,
defaults)`: the defaults, then `.native(...)`, then the options, a warning where the options
  override `.native(...)`.
- The base checks every argument before a driver sees it, fills the defaults of the options, runs
  the tool loop, parses structured output and handles the timeout and the caller's signal; a
  driver implements the protected methods (`complete`, `streamReply`, `embedTexts`, `check`, ...)
  and maps the errors of its library to the error classes of `@leyyo/llm` in `errorClassOf`; an
  HTTP status goes through `statusClassOf(status)` of the base, the same table for every driver
  (408 and 504 are `LlmTimeoutError`).
- A driver whose provider makes no embeddings sets `hasEmbeddings` to `false` (Anthropic) and
  its `embedTexts` rejects with `noEmbeddings()` of the base. A driver that reranks sets
  `hasRerank` to `true` and implements `rerankDocuments`; one that does not chat (Voyage,
  Jina) sets `hasChat` to `false`. The providers without a library extend `LlmHttpBase` and call
  `post(native, path, body, call)` (`postStream` for server-sent events). The
  other flags (`hasImageUrls`, `fileTypes`, `hasFileUrls`, `audioTypes`, `hasAudioUrls`,
  `hasReasoning`, `hasReasoningBudget`,
  `hasPromptCache`) are getters, `false` or empty in the base; a driver overrides what its
  provider takes, and the base refuses the rest before the driver sees it. A driver gives
  `maxRetries` to its library's own retry.
- `LlmHost` registers a non-critical health check per model (`llm-<name>`, running `ping()`) in
  `healthChecks` of `@leyyo/core`, and `llmMetrics` creates its metrics through `metricFactory`
  (`llm_operations_total{connection, op, result}`, `llm_operation_duration_seconds{connection,
op}`, `llm_tokens_total{connection, model, kind}`, `llm_cost_total{connection, model}`); labels
  never hold a prompt or an answer
  (`inf.4.3`). `@leyyo/app-infra` plugs itself into the core contracts; the package never depends
  on it (`inf.8.1`), and tests use the recorder of `testTool.infra()`.
- Hooks (`docs/hooks.md` of leyyo/common-mono): `llms.hook(...)` attaches an `LlmHook`
  (`SourceHook` of `@leyyo/core`) or a transport to `llmHooks` (`src/hooks.ts`, not exported).
  `LlmBase.connect()` calls `sourceHookTool.opened(...)` after a successful open and `close()`
  calls `sourceHookTool.closed(...)`, so every driver and the memory model report; `llms.$testReset()`
  forgets the hooks too.
- A connection's own hooks: `.hook(...)` of `LlmSetup` collects them into a `HookSet` of that
  connection (created on the first call; its `add` runs `attachGuard`). The set travels like
  `.native(...)`'s library: the factory's last argument, every driver's constructor, `LlmBase`'s
  constructor, which passes it as `own` to `sourceHookTool.opened(...)` and `.closed(...)`. A new
  driver passes `hooks` through its `create` lambda and constructor. `llms.hook(...)` takes
  `HookAddOptions` (`override`).
- Every package registers itself with `packageGuard` in `src/guard.ts`, the first import of its
  `index.ts`.
- Error and literal texts live in `src/assets/i18n/en.json` (the leyyo `txt` rule); a test checks
  them.

## Tests

- Vitest; tests live in each package's `test/` folder as `*.test.ts`, named by their id
  (`[llm-t12] ...`, numbers from `commands/next-id.cjs` of leyyo/common-mono).
- `describe`/`test` are imported from `vitest` (never `it`); assertions use `node:assert`
  (`import { strict as assert } from 'node:assert'`), and `testMatch` of `@leyyo/core/testing`
  where it has no form (`same`, `like`, `error`, `anyOf`, `text`, `someOf`). Never Vitest's
  `expect`; ESLint asks for `test` and for an assertion in every test.
- Test runs are quiet: console output shows only for failing tests.
- A test never loads the config from the process environment (`envSource()`): the keys of a real
  run on the developer's machine (`LLM_OPENAI_BASE_URL` of `ly-ollama`, ...) would win over what
  the test set (llm-363). A test of the `LLM_*` keys hands them to
  `config.load({ sources: [testTool.source({ LLM_OPENAI_API_KEY: 'sk-main', ... })] })`;
  `vi.stubEnv` is only for a variable the provider's own library might read
  (`OPENAI_API_KEY`, `ANTHROPIC_AUTH_TOKEN`), in a test that proves the client does not. Only the
  tests of a real provider read the machine's keys, with `testTool.envOf('LLM_OPENAI')`.
- The shared helpers come from `@leyyo/core/testing` (`testTool`: config sources, `codeOf`,
  `rejectionOf`, `flush`, `envOf`) and `@leyyo/test` (`guardSuite` for every `guard.test.ts`,
  `dataSourceContractSuite` for the contract of the area in `workspaces/base/test/contract.test.ts`,
  `testKit.httpServer`); they are dev dependencies of the root. The contract runs through the fake
  driver of the base (`test/fake.ts`); the pool's `$testReset` also forgets the health checks the host registered.
- The memory implementation of the base (`prv.6.8`, `dsr.6.1`) is `LlmMemory`, without a config;
  the shared suite of `@leyyo/llm-testing` (`llmSuite`) runs against it, and every driver runs it
  too when its own keys are set (`dsr.7.1`, read with `testTool.envOf('LLM_OPENAI')`), skipped
  otherwise. Every driver also has offline tests on a fake HTTP server (`testKit.httpServer`); no
  test calls a provider without its keys.
  | Keys                                                                                         | Provider                                                                    |
  | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
  | `LLM_OPENAI_API_KEY` or `LLM_OPENAI_BASE_URL`; `_MODEL`                                      | OpenAI, or a compatible server (`http://localhost:41434/v1` of `ly-ollama`) |
  | `LLM_AZURE_OPENAI_ENDPOINT`, `_API_KEY`, `_API_VERSION`, `_MODEL`                            | Azure OpenAI; the models are deployments                                    |
  | `LLM_QWEN_API_KEY`, `_REGION`                                                                | Qwen on Model Studio                                                        |
  | `LLM_ANTHROPIC_API_KEY`; `_MODEL`                                                            | Anthropic                                                                   |
  | `LLM_GOOGLE_API_KEY`; `_MODEL`, `_EMBEDDING_MODEL`                                           | the Gemini API                                                              |
  | `LLM_MISTRAL_API_KEY`; `_MODEL`, `_EMBEDDING_MODEL`                                          | Mistral                                                                     |
  | `LLM_BEDROCK_REGION`, with `_ACCESS_KEY_ID`, `_SECRET_ACCESS_KEY` or the AWS chain; `_MODEL` | Bedrock                                                                     |
  | `LLM_OLLAMA_BASE_URL`; `_MODEL`, `_EMBEDDING_MODEL`                                          | Ollama, `http://localhost:41434` of `ly-ollama`                             |
  | `LLM_COHERE_API_KEY`; `_MODEL`, `_EMBEDDING_MODEL`, `_RERANK_MODEL`                          | Cohere (no account yet)                                                     |
  | `LLM_VOYAGE_API_KEY`; `_EMBEDDING_MODEL`, `_RERANK_MODEL`                                    | Voyage AI (no account yet)                                                  |
  | `LLM_JINA_API_KEY`; `_EMBEDDING_MODEL`, `_RERANK_MODEL`                                      | Jina AI (no account yet)                                                    |
- A local run: the container `ly-ollama` of the leyyo catalog (`test-containers/README.md` of
  leyyo/docker-compose; `docker compose -f ~/projects/leyyo/docker-compose/test-containers/compose.yaml --profile ollama up -d`,
  then its one-time model pulls) with `qwen2.5:1.5b` and
  `all-minilm`; it serves the Ollama driver and, at `/v1`, the OpenAI driver.
- A suite against a server that answers one request at a time (the catalog's Ollama on a CPU: one
  slot) sets `exclusive` of `llmSuite` to the address of the server (`localhost:41434`), in every
  file that runs against it: the Ollama file and the OpenAI file at `/v1` take turns test by test
  through `LlmSuiteLock`, a lock in the temporary folder of the system, so a test is never timed
  on another file's request (the agent's decision, llm-369, 2026-12-23; `docs/design.md`). The
  wait for the lock is the `beforeEach`'s, not the test's. The 120 s of a test is the suite's for
  every target; only a target measured slow sets its own `timeoutMs`, with the measurement next to
  it (the two files of the catalog's CPU Ollama: 300 s), never a raise of the suite's limit.
- A suite gated on a provider's keys names what it runs against with `vitestKit.useRealRun(...)`
  of `@leyyo/test`. A full run with the keys and `LEYYO_REAL_RUNS=1` (`LEYYO_REAL_RUNS=1 npm test`)
  records it in `docs/real-runs.json`; never record with a filter (`-t`, one file), and never
  write a line by hand.

## Before committing

`npm run check` must pass. Packages version on their own: every commit raises the version of each
package it changes and leaves the others as they are. Stage the files (`git add`), then
`leyyo commit "<message>"` raises the build number of the changed packages when needed
(`leyyo bump minor -w <workspace>` and the like for a bigger step). The pre-commit hook
(`leyyo guard`) refuses a commit that leaves a changed package at its version in `HEAD` or moves the
version of a package that did not change.
