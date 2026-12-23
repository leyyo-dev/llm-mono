# leyyo/llm-mono design

Status: written 2026-11-07; the base and eight drivers, on the leyyo `dsr` rule since 2026-11-08. The decisions are in section 9; what is
left is in `todo.md`.

## 1. Goal and scope

Named models of large language model providers, set up the same way for every provider and handed
to the application through DI. It follows the shape of leyyo/sql-mono and leyyo/vector-mono and is
a thin layer:

- one setup chain per provider (`.configure(...)`, `.native(...)`, `.attach()`), with the same
  Leyyo options for all of them,
- named models, opened on their first call (at start when eager) and closed at shutdown,
- chats (`chat`), streamed chats (`stream`), tools, structured output, a tool loop (`run`) and
  embeddings (`embed`); the driver's own client (`native`) for everything else,
- one set of error classes, one shape of messages, answers and usage, mapped from every driver.

Out of scope, for good or for now:

- **Agent frameworks** (LangChain, LangGraph, Mastra, the Agents SDKs). `run` is the only loop; an
  adapter may come later (`todo.md`).
- **Audio output, speech to text and text to speech, image generation, uploaded files (file
  ids), batches, fine-tuning, realtime.** Through `native`. Images, documents and recordings
  inline or by URL are message parts.
- **Prompt templates, memory of conversations, retrieval.** The application's business; vectors
  go to leyyo/vector-mono.
- **Reading `process.env`.** Every driver has an on-demand config (`LLM_{DRIVER}_*`) that the
  config engine reads when a connection uses it; the options of code need none.

## 2. Data sources, not providers

LLM providers are remote systems (`prv.6.1`), data sources of the leyyo `dsr` rule: several of a
kind (two OpenAI accounts, a cheap and a strong model), each owning a client.

| graphdb-mono   | llm-mono     | Role                                                                   |
| -------------- | ------------ | ---------------------------------------------------------------------- |
| `GraphdbBase`  | `LlmBase`    | abstract base of a connection; drivers extend it                       |
| `GraphdbSetup` | `LlmSetup`   | the setup chain, ending with `.attach()`                               |
| `graphs`       | `llms`       | the pool of attached connections, by name (`main` default)             |
| `GraphHost`    | `LlmHost`    | joins the lifecycle: opens the eager ones at start, closes at shutdown |
| `@InjectGraph` | `@InjectLlm` | lazy accessor over the pool                                            |

Every driver `@leyyo/llm-{driver}` has `Llm{Driver}` (the DI class), `Llm{Driver}Setup`,
`Llm{Driver}Options` (extending `LlmOptions`), `Llm{Driver}Config` (extending `LlmConfig`, an
on-demand section `LLM_{DRIVER}_*`) and its FQN token `LLM_{DRIVER}_CONFIG`
(`'leyyo.llm.{driver}.Llm{Driver}Config'`). The options and the config are the same interface
(`C` = `O`): everything a driver needs fits in the environment; objects (credential providers,
`fetch`, headers) go into `.native(...)`.

A named instance is a client with defaults (`model`, `embeddingModel`, `maxTokens`, `timeoutMs`,
`streamIdleTimeoutMs`, `pingTimeoutMs`);
every call may name another model of the same provider.

## 3. Packages

| Folder                    | Package                   | Library                                         | Embeddings |
| ------------------------- | ------------------------- | ----------------------------------------------- | ---------- |
| `workspaces/base`         | `@leyyo/llm`              | none; `LlmMemory` in memory                     | yes        |
| `workspaces/openai`       | `@leyyo/llm-openai`       | `openai`: OpenAI, compatible servers            | yes        |
| `workspaces/qwen`         | `@leyyo/llm-qwen`         | `openai` through `@leyyo/llm-openai`, DashScope | yes        |
| `workspaces/azure-openai` | `@leyyo/llm-azure-openai` | `AzureOpenAI` through `@leyyo/llm-openai`       | yes        |
| `workspaces/anthropic`    | `@leyyo/llm-anthropic`    | `@anthropic-ai/sdk`                             | no         |
| `workspaces/google`       | `@leyyo/llm-google`       | `@google/genai`: Gemini API and Vertex AI       | yes        |
| `workspaces/mistral`      | `@leyyo/llm-mistral`      | `@mistralai/mistralai`                          | yes        |
| `workspaces/bedrock`      | `@leyyo/llm-bedrock`      | `@aws-sdk/client-bedrock-runtime`, Converse API | yes        |
| `workspaces/ollama`       | `@leyyo/llm-ollama`       | `ollama`: local and self-hosted models          | yes        |
| `workspaces/cohere`       | `@leyyo/llm-cohere`       | none (`fetch`), API v2: Command chat            | yes        |
| `workspaces/voyage`       | `@leyyo/llm-voyage`       | none (`fetch`); no chat                         | yes        |
| `workspaces/jina`         | `@leyyo/llm-jina`         | none (`fetch`); no chat                         | yes        |

Cohere, Voyage and Jina also rerank (`hasRerank`, `rerank(query, documents)`, 2026-12-18). Their
APIs are small JSON endpoints, so their drivers load no library: they extend `LlmHttpBase` of the
base (`fetch`, the bearer key, the status table of `statusClassOf`, `LlmHttpStatusError` as the
cause) and Voyage and Jina set `hasChat` to `false`. Cohere's driver also chats on `/v2/chat` (the
Command models, streaming over server-sent events through `postStream`, tools, structured output,
thinking). The input type of an embedding (Cohere's `input_type`,
Voyage's `input_type`, Jina's `task`) is an option of the connection, not of the call: a service
that embeds queries and documents opens two connections.

`workspaces/mcp` (`@leyyo/llm-mcp`) is no driver: it serves the `@Tool` methods of a service as
the tools of an MCP server on `@modelcontextprotocol/sdk` (the low-level protocol server, since the
input schemas are the JSON Schemas `@leyyo/doc` writes from the DTOs, not zod). Its handlers run
in the context `mcp`, compiled with `compileHandler` of `@leyyo/core`, and every call goes through
`HandlerPlan.invoke` with the caller of the MCP request as `CALL_REQUEST`. The HTTP transport is
stateless (JSON answers, no session); `connect` takes any other transport of the SDK.

`workspaces/a2a` (`@leyyo/llm-a2a`) serves the same tools as the skills of an A2A agent on
`@a2a-js/sdk` (protocol 1.0, JSON-RPC binding): the SDK's `DefaultRequestHandler` and
`JsonRpcTransportHandler` keep the tasks, and an `AgentExecutor` of the package runs a skill
through `ToolSet.run` of `@leyyo/llm-mcp`, the compiled tools both protocols share. A message
names its skill in `metadata.skill` and carries its input as a data part; a refusal (4xx) rejects
the task, any other error fails it. `A2aRemoteAgent` calls other agents the same way.

## 4. The API

```ts
LlmOpenai.configure(LLM_OPENAI_CONFIG); // `main`, LLM_OPENAI_*, built when the application starts
const chat = LlmOpenai.create('chat')
  .configure({
    apiKey,
    model: 'gpt-5-mini',
    embeddingModel: 'text-embedding-3-small',
    timeoutMs: 60_000,
  })
  .native({ fetch: tracedFetch }) // the library's own options, below the options
  .hook(auditHook) // the hooks of this connection only
  .attach(); // optional: builds it here and returns it
LlmOllama.named('local').configure(LLM_OLLAMA_CONFIG).optional(); // LLM_OLLAMA_LOCAL_*

const answer = await chat.chat({
  system: 'You answer briefly.',
  messages: [{ role: 'user', content: 'What is the capital of France?' }],
});
// { model, message, text, reasoning?, toolCalls, finish, usage, output? }

for await (const chunk of chat.stream({ messages })) {
  // { type: 'reasoning' | 'text', text } ..., then { type: 'done', response }
}

const {
  response,
  steps,
  messages: all,
  usage,
} = await chat.run({
  messages,
  tools: [{ name: 'get_weather', description, parameters, execute: (input) => weatherOf(input) }],
});

const { vectors, inputTokens } = await chat.embed({ inputs: ['a text', 'another'] });
```

- **Setup.** `{Driver}.configure(...)` sets up `main`, `{Driver}.named(name).configure(...)` or
  `{Driver}.create(name)` another name, read from `LLM_{DRIVER}_{NAME}_*` with a config token.
  Each setup method is called once (`.hook(...)` may repeat) and none after the connection is
  built; the errors of the setup name the driver's own class in their fix (`LlmAnthropic.named(...)`).
  `.attach()` is optional: a setup left without it is built when the application starts.
  `.optional()` lets the application start without the connection: it is retried in the
  background and its calls fail with `LlmUnavailableError` until it is back. The pool gives the
  connections by name (`llms.get(name)`, `llms.find(name)`, `llms.list()`), `@InjectLlm(name?)`
  injects one, and `LlmHost` registers them at start (reading every config), opens the eager ones
  there and closes all at shutdown; any other opens on its first call.
- **Calls.** `chat`, `stream`, `run` and `embed` take `model` (another model of the same
  provider), `signal`, and for chats `system`, `tools`, `toolChoice`, `maxTokens`, `temperature`,
  `topP`, `stop`, `output`, `reasoning` and `promptCache`; the defaults of the options fill what a
  call leaves out (`model`, `embeddingModel`, `maxTokens`, the timeouts).

- **Messages.** `user` (text, images inline or by `url`, files: `{ type: 'file', mediaType, data
| url, name? }`, recordings: `{ type: 'audio', mediaType, data | url }` of an `audio/*` type),
  `assistant` (reasoning, text, tool calls) and `tool` (tool results); the
  system prompt is `system`. Content is a text or a list of parts; drivers receive parts only.
  The first message is from the user (Anthropic and Gemini require it).
- **What a driver takes.** The base refuses, with `leyyo.llm.not-supported`, what the driver
  cannot pass on, never leaving it out silently, by the flags of `LlmBase`: `hasImageUrls`,
  `fileTypes` (media types, `text/*` for a whole kind), `hasFileUrls`, `audioTypes`,
  `hasAudioUrls`, `hasReasoning`, `hasReasoningBudget`, `hasPromptCache` (and `hasEmbeddings`).
  They are getters; a driver overrides only what its provider does (OpenAI's `hasFileUrls` and
  `audioTypes` depend on its `api`).
- **Audio.** A recording is a message part of the base (the leyyo `prd.5.1`: a type of a message
  the drivers map, at no cost to those who don't send one). OpenAI (Chat Completions, also
  Azure): `input_audio` of wav and mp3, inline, for the audio models; Qwen: `input_audio` inline as
  a data URL or by address (Qwen-Omni); Gemini: `inlineData` or `fileData` of WAV, MP3, AIFF, AAC,
  OGG, FLAC; Mistral: `input_audio` chunks of WAV, MP3, FLAC, OGG, inline (Voxtral); Bedrock:
  Converse `audio` blocks (AAC, FLAC, M4A, MP3, OGG, Opus, PCM, WAV, WebM), inline. Anthropic,
  Ollama and OpenAI's Responses API take none. The adapters map LangChain's `audio` and
  `input_audio` blocks and the AI SDK's `audio/*` file parts.
- **Computer use** is a tool of one provider, so it lives in its driver (`prd.5.3`):
  `computerUse: { displayWidth, displayHeight, environment }` of `@leyyo/llm-openai` (the
  Responses API only) adds the `computer_use_preview` tool. A
  `computer_call` of the answer is a tool call named `openaiComputer.toolName` (`computer`),
  its input an `OpenaiComputerCall` (`actions` in camelCase, `safetyChecks`, the `itemId` sent
  back); `openaiComputer.resultOf(call, screenshot, acknowledged)` makes its result, sent as a
  `computer_call_output` with the screenshot. The reasoning items keep their id (in `signature`)
  and go back before the call, as the API needs. `run` stops at a computer call (no handler has
  its name); the application drives the computer. The part that drives one (screenshots, clicks)
  is a workspace of its own later, `@leyyo/llm-computer` (`todo.md`), so the driver stays
  light.
- **Tools** have a name, a description and a JSON Schema or a zod schema (`@leyyo/rule-zod`) of
  their arguments; drivers get JSON Schema only (`LlmPromptTool`), a zod schema turned with
  `z.toJSONSchema` (its output shape, `additionalProperties: false` for objects, no `$schema`). `toolChoice` is
  `auto`, `none`, `required` or `{ name }`. Providers that cannot force a tool (Ollama, `none` on
  Bedrock) do their best and say so in the driver's JSDoc.
- **Structured output.** `output: { name, schema }`; the answer is JSON of the schema, parsed into
  `output`. Drivers use the provider's own form (OpenAI and Mistral `json_schema`, Gemini
  `responseJsonSchema`, Ollama `format`, Qwen `json_object` with the schema in the system prompt)
  or a forced tool. An answer that is not JSON is `LlmOutputError`. A zod schema validates (and
  transforms) `output` with `validator.parse`; a misfit is `LlmOutputError` with the
  `ValidationError` as its cause. A JSON Schema is not checked; that stays the application's.
- **Reasoning.** `reasoning: { effort? } | { budgetTokens? }` (`LlmReasoningEffort`: `low`,
  `medium`, `high`; a budget of at least 1024; not both). Drivers of budgets map an effort to
  `LLM_REASONING_BUDGETS` (`budgetOf`). The reasoning comes back as reasoning parts first in the
  answer's message (with the provider's `signature`, or its encrypted `data`), joined in
  `reasoning`, and as `reasoning` chunks of a stream. Anthropic and Bedrock get signed reasoning
  back with the next chat; the other drivers leave it out of the request.
- **Prompt caching.** `promptCache: true` caches the prefix (system, tools, every message but the
  last): Anthropic `cache_control` and Bedrock `cachePoint` markers at its end; OpenAI, Google,
  Qwen and Ollama cache on their own and take it as it is; Mistral refuses it.
- **Finish.** `stop`, `length`, `tool-calls`, `content-filter`, `other` (`LlmFinish`).
- **Usage.** `inputTokens` and `outputTokens` of every answer, 0 where the provider does not say;
  `cachedInputTokens`, `cacheWriteTokens` (of the input) and `reasoningTokens` (of the output)
  where the provider gives them and they are not 0; `cost` when the model has a price in the
  options (`prices`, per million tokens: `input`, `output`, `cachedInput?`, `cacheWrite?`; looked
  up by the model that answered, then the one asked for). `run` adds the usages of its steps up.
- **Retries.** `maxRetries` of the options and the config goes to each library's own retry:
  `maxRetries` of OpenAI and Anthropic, `httpOptions.retryOptions.attempts` of Google,
  `maxAttempts` of Bedrock, a backoff of about that many waits for Mistral (its SDK retries by
  time); the Ollama library has none, so more than 0 stops `connect`. No retry policy of its own
  (`prd.5.4`): a retry shared by the areas is util-mono's `@leyyo/util-retry`, which an
  application wraps a call in; a retry that must survive a restart is a job of a queue.
- **The tool loop.** `run` sends the chat, runs every called tool that has `execute`, sends the
  results back, and stops when the model answers without tools, when it calls a tool without code
  (for the application to answer), or with `LlmStepLimitError` after `maxSteps` (10). A tool that
  throws is logged and becomes a failed result with a generic text (`The tool failed.`; its
  message may hold data of the application, so it never reaches the provider), and the loop goes
  on. Arguments a driver cannot read as a JSON object (truncated or malformed) fail the answer
  with `LlmOutputError` (`reason: 'tool-arguments'`, `toolCallOf` of the base), so no tool runs
  with `{}`. Arguments that do not
  fit the zod schema of a tool never reach `execute`: they become a failed result with every
  violation and its path, so the model can call again. A forced tool choice is
  forced in the first step only.
- **Embeddings.** `embed({ inputs, dimensions? })` gives one vector per input; drivers split long
  lists into the provider's batch size. `hasEmbeddings` is `false` for Anthropic.
- **Timeout and cancel.** Every call has a timeout by default, a generous ceiling that only stops
  waiting forever (the user, 2026-11-15): `timeoutMs` (10 minutes) for a chat or an embedding,
  `streamIdleTimeoutMs` (2 minutes) for the wait for each chunk of a stream, `pingTimeoutMs` (15
  seconds) for the health check; 0 turns one off. None of the libraries bounds a call that stalls
  after its headers on its own (Google's turns Node's fetch timeouts off and has none; Bedrock's
  handler has none unless configured; the timeouts of OpenAI and Anthropic end at the headers), so
  the base races each call and aborts its signal; the drivers pass the timeout to their library
  too where it has the same kind. A timeout fails with `LlmTimeoutError`; the caller's `signal`
  cancels with `LlmCancelledError`. Both reach the provider's request. A timeout never marks an
  optional connection down (one slow call says nothing of the provider), nor do refused
  credentials.
- **Streams.** The idle timer runs only while the stream waits for the provider, never while the
  caller holds a chunk, so a slow consumer never aborts a healthy request. A caller that leaves
  the stream (`break`, `return()`, `throw()`) aborts the request, so the provider stops generating
  and billing; an error the caller throws into the stream is its own, never mapped or counted as
  the provider's. A stream that ends without its final event (a proxy that closes the body
  halfway) fails with `LlmProviderError` `reason: 'truncated'`, never a cut answer as `stop`. The
  AI SDK model aborts the request when its stream is cancelled, or collected unread.
- **Refusals and output.** A refusal of the model (OpenAI's `refusal`) is the text of the answer
  with `finish: 'content-filter'`; structured output is not parsed then (`output` stays out). An
  answer that is not JSON is `LlmOutputError` (`reason: 'not-json'`) without the parser's error,
  which quotes the answer. A zod type JSON Schema cannot hold (a date, a bigint, a transform) is
  refused with `leyyo.llm.invalid-request` before the call.

## 5. Errors

| Class                    | Base                      | When                                                                 |
| ------------------------ | ------------------------- | -------------------------------------------------------------------- |
| `LlmUnavailableError`    | `ServiceUnavailableError` | not reachable, overloaded, 5xx                                       |
| `LlmTimeoutError`        | `GatewayTimeoutError`     | one call timed out (408, 504, `timeoutMs`)                           |
| `LlmAuthenticationError` | `BaseError`               | credentials refused or no right to the model                         |
| `LlmQuotaError`          | `TooManyRequestsError`    | rate limit, quota; `retryAfterMs` in its params when the answer says |
| `LlmRequestError`        | `BaseError`               | unknown model, prompt too long, a tool or schema refused             |
| `LlmOutputError`         | `BadGatewayError`         | structured output or tool arguments not JSON (of schema)             |
| `LlmStepLimitError`      | `BaseError`               | the tool loop reached `maxSteps`                                     |
| `LlmCancelledError`      | `BaseError`               | the caller's signal aborted the call                                 |
| `LlmProviderError`       | `BaseError`               | anything else                                                        |

The errors carry `llm` (the connection) and `op` (`chat`, `stream`, `run`, `embed`, `rerank`, `ping`) in
their params, and a `reason` where one class covers several cases: `LlmRequestError`
`unknown-model`, `embedding-family`, `reasoning-family`, `image-format`; `LlmOutputError`
`not-json`, `not-of-schema`, `tool-arguments`; `LlmProviderError` `truncated`, `no-answer`,
`vector-count`, `result-index`; `LlmUnavailableError` `not-connected`. The HTTP status comes from the class (its
`$status`, set by `@leyyo/core`), never from a driver.

Mistakes in the code are `DeveloperError`s with a key: `leyyo.llm.invalid-name`,
`invalid-options`, `invalid-request`, `no-model`, `no-embeddings`, `no-rerank`, `no-chat`, `no-retries`, `not-supported`, `not-open`,
the drivers' `leyyo.llm.openai.responses-only`, `openai.no-stop`, `openai.invalid-computer-use`,
`openai.computer-tool-name`, `openai.computer-output`, `qwen.no-responses`,
`google.no-media-type`, `google.credentials-without-vertex`, `google.repeated-credential`,
`ollama.no-retries`, the adapters' `langchain.unsupported` and `ai-sdk.unsupported`, the setup's
`missing-options` (with `leyyo.core.config.no-config`, `leyyo.core.config.wrong-config`,
`leyyo.core.setup.repeated-option` and `leyyo.core.setup.attached` of `@leyyo/core`), and the pool's `not-found`, `wrong-class`,
`duplicate-name`.

## 6. Lifecycle, health and metrics

A connection opens on its first call (`chat`, `stream`, `run`, `embed`, `ping`), where the driver
loads its library (`await import(...)`) and makes its client; concurrent first calls share one
open, and a failed one gives the call its error and is tried again by the next. `LlmHost` reads
the config of every connection at start, so a wrong config still stops the start, and opens there
only the eager ones (`eager`, `LLM_{DRIVER}_EAGER`, `LLM_EAGER` of `LlmAreaConfig`, which wins;
`LlmMemory` is eager unless told otherwise, through `static defaultEager`).
`connect` creates the client and makes no call, so a provider that is down does not stop the
start. `ping` makes one cheap call that needs the provider and the credentials (listing the
models; Bedrock resolves its credentials, its runtime API has no list), never a chat. With
`@leyyo/app-infra` loaded, `LlmHost` registers a non-critical health check `llm-<name>` and attaches
`llmMetrics`; while a connection was never opened its check does not run and answers `UP` with
`{ connection: 'idle' }`. The metrics: `llm_operations_total{connection, op, result}`,
`llm_operation_duration_seconds{connection, op}`, `llm_tokens_total{connection, model, kind}` and
`llm_cost_total{connection, model}` (the `cost` of the priced models).
Labels never hold a prompt, an answer or a tool argument (`inf.4.3`). After a connection opened
and closed, the hooks of `llms.hook(...)` are told (`opened`, `closed`; `docs/hooks.md` of
leyyo/common-mono), the API keys as digests.

A connection attached after `LlmHost.connect` ran (2026-12-23, record-39 of leyyo/common-mono;
decided by proposal, by the session that works the todo, not by the user yet; the same design as
`CacheHost` of cache-mono and `SearchHost` of search-mono): the host takes in what is attached late,
instead of the application declaring `before: [LlmHost]` on its hook (which works, and stays
allowed). Before, such a connection was never registered with `connections`, had no health check,
was never opened when eager, and its first call failed. The pool tells the host of every attach
through its own watch, `llms.$leyyo.watch` (`createAttachWatch` of `@leyyo/core` 2.0.269, the floor
of the base since; the host watches from the moment it took its list until its shutdown hook). The
host registers it with `connections` in the attach itself, so its first call opens it whichever hook
uses it first, and gives it its health check; reading its config and `connections.start` (the open
of an eager one) run in the background. `LlmHost.connectLate`, a hook of `ready` and of `verify`
(after every ready hook), waits for them and throws the first failure, so a wrong config or an eager
required one that cannot open fails the start with its own error. After `verify` nothing waits: the
failure is logged as an error (`an llm connection attached after the start failed`) and the call
fails with it; the next one tries again. The shutdown hook closes everything attached, late ones
included, and ends the watch: one attached after it is not opened (llm-t377 … llm-t379). Not
covered: a host that is itself first loaded inside a hook (a plain `import()` with no static import
of `@leyyo/llm` anywhere) has no bootstrap hook in that start, so nothing watches. Known limit, kept
on purpose: a connection attached while the application runs gets no decorated classes.

## 7. Memory implementation

`LlmMemory` (`prv.6.8`, `dsr.6.1`; in `/testing` by `prv.6.11`) has no config: `.configure(...)` takes only options. It answers in the process: the replies pushed to `native.replies` first,
then on its own (JSON of the schema for structured output, a call of a tool the user names or that
is forced, the outputs of the tools after their results, the user's text otherwise). A word is a
token; its embeddings hash the words, so texts that share words are close. It keeps every prompt
in `native.prompts`. It opens at start unless `eager: false`, so a test pushes its replies right
after the start. The shared suite runs on it.

## 8. Tests

`@leyyo/llm-testing` exports `llmSuite(file, { attach, unknownModel?, gaps? })`: ping, a chat, a
cut answer, a stream, a tool call, the tool loop, structured output, embeddings, an unknown model,
a cancelled call, a closed model, a zod tool in `run` and zod structured output. Every driver runs it when its own keys are set (`dsr.7.1`;
`testTool.envOf('LLM_OPENAI')` of `@leyyo/core/testing`), skipped otherwise, and has offline tests
on a fake HTTP server of its API (`testKit.httpServer` of `@leyyo/test`). Every test of the suite
has 120 s, for every target. The live Ollama tests (the Ollama file, and the OpenAI file at `/v1`)
run on the catalog's test model `leyyo-test`, 8 threads (llm-376, 2026-12-23).

## 9. Decisions

- 2026-11-07: model providers, not agent frameworks, are the drivers; the tool loop lives in the
  base and runs on every driver.
- 2026-11-07: embeddings belong here (`embed`); vector-mono stores vectors and never depends on
  llm-mono.
- 2026-11-07: Qwen runs on DashScope's OpenAI-compatible API, as a driver on `@leyyo/llm-openai`
  (`LlmQwen extends LlmOpenai`); Qwen on Ollama or vLLM goes through those drivers.
- 2026-11-07: OpenAI runs on the Chat Completions API, which the compatible servers share; the
  Responses API later (`todo.md`). Done 2026-11-13, see below.
- 2026-11-07: `connect` makes no call to the provider; `ping` does.
- 2026-12-18 (todo llm-15): the OpenAI-compatible providers have presets, `preset` of
  `@leyyo/llm-openai` (`deepseek`, `groq`, `openrouter`, `together`, `xai`): the address of the
  API only, below `baseUrl` and `.native(...)`; no default model, as the providers rename theirs
  often. Qwen and Azure OpenAI have their own address and leave `preset` out of their options.
  Rerank (`hasRerank`, `rerank`) with Cohere, Voyage and Jina is still open.
- 2026-11-07: tool parameters and output schemas are JSON Schema objects; zod schemas through
  `@leyyo/rule-zod` later. Done 2026-11-13, see below.
- 2026-11-08: the leyyo `dsr` rule: `LlmBase`, `LlmSetup` with one `.configure(options | token)`
  and `.native(...)`, `Llm{Driver}` with an on-demand `Llm{Driver}Config` (`LLM_{DRIVER}_*`, API keys
  and AWS secrets `@Secret()`, the library's own non-secret variables as aliases), `main` as the
  default name, `LlmMemory`. A driver gives its library every value explicitly (`null` or empty
  where the library would read its own variable), so `OPENAI_API_KEY` and the like are never read
  behind the config.
- 2026-11-08: Azure OpenAI is its own driver, `@leyyo/llm-azure-openai`, no longer a mode
  (`.azure(...)`) of the OpenAI driver: it is another provider's server that speaks OpenAI's
  protocol, with its own keys (endpoint, API version, deployment, `AZURE_OPENAI_*`), so `dsr.5.7`
  gives it its own config, and `dsr.3.3` allows one config, options and DI class per package.
  `LlmAzureOpenai extends LlmOpenai` and its options extend `LlmOpenaiOptions`, as for Qwen.
- 2026-11-08: Vertex AI stays a mode of `@leyyo/llm-google` (`isVertex`): the same provider, the
  same library and models, a flag of the client.
- 2026-11-08: hooks (`docs/hooks.md` of leyyo/common-mono): `llms.hook(...)` with `LlmHook`
  (`= SourceHook`); the base tells them after `connect` and `close`.
- 2026-11-13: zod schemas of `@leyyo/rule-zod` (a peer dependency of `@leyyo/llm`) next to JSON
  Schema for tools and structured output; the base turns them into JSON Schema and validates the
  tool arguments of `run` and `output` with `validator.parse`.
- 2026-11-13: images by URL and files are message parts; reasoning (effort or budget) and its text;
  prompt caching with markers where the provider needs them; the flags of `LlmBase` say what a
  driver takes, and the base refuses the rest with `leyyo.llm.not-supported` instead of dropping
  it. Reasoning parts stay in the answer's message, so a tool loop with Anthropic's signed
  thinking works on every driver.
- 2026-11-13: the OpenAI Responses API is a mode of `@leyyo/llm-openai` (`api: 'responses'`), with
  the built-in web search and file search per connection; Azure OpenAI inherits it, Qwen refuses
  it (DashScope's compatible API is Chat Completions).
- 2026-11-13: `maxRetries` goes to each library's own retry; `prices` give a `cost` per call and
  `llm_cost_total`.
- 2026-11-14: recordings are message parts of the base (`LlmAudioPart`, `audioTypes`,
  `hasAudioUrls`), mapped by OpenAI, Azure OpenAI, Qwen, Google, Mistral and Bedrock and by both
  adapters; computer use of OpenAI's Responses API is mapped in `@leyyo/llm-openai`
  (`computerUse`, `openaiComputer`), the computer itself is left to `@leyyo/llm-computer`; no
  retry policy of the LLM area: `maxRetries` stays the libraries', shared retries come from
  `@leyyo/util-retry` of util-mono and durable ones are queue jobs (`prd.5`).
- 2026-11-27: a connection opens on its first call, not at start (the leyyo `dsr.3.8` rule; its
  `direction` is `outbound`), so an application that never calls a model loads no library. The
  driver loads its library in `open()` through `src/{driver}-library.ts`, and the library is
  re-exported only from the driver's `/sdk` subpath (`openai`, `anthropic`, `genai`, `mistral` and
  `mistralErrors`, `bedrock`, `ollama`), never from its main entry. `eager` (option),
  `LLM_{DRIVER}_EAGER` and `LLM_EAGER` (`LlmAreaConfig`, it wins) open it at start. A driver on
  `@leyyo/llm-openai` builds its client in `clientOf(options, sdk)` from the loaded module.

- 2026-12-02 (common-1597, review 2 17b-16, 17b-30, 17b-37): a stalled answer is a timeout:
  undici's `UND_ERR_HEADERS_TIMEOUT` and `UND_ERR_BODY_TIMEOUT`, in the error or its cause chain,
  are `LlmTimeoutError` (`reason` the code) in `mapError` of the base, before the driver's
  `errorClassOf`, for every driver; Ollama no longer counts them as unavailable. A timeout never
  marks an optional connection down. A dispatcher of the `undici` package with the limits off was
  not added (a new dependency, and a known source of breakage against the undici inside Node); the
  README says to ask an answer longer than 5 minutes as a stream or with `maxRetries: 0`.
- **Unit tests never read the machine's keys** (llm-363, 2026-12-23; decided by Claude): the tests
  of the `LLM_*` keys stubbed their values into the process (`vi.stubEnv`) and loaded the config
  with `envSource()`, so every other key of the process was read too. With the keys of a real run
  set (`LLM_OPENAI_BASE_URL` of `ly-ollama`), llm-t244 and llm-t313 failed: the main connection's
  own key won over the `OPENAI_BASE_URL` fallback the test meant, and over the preset's address.
  The same pattern stood in the config test of every driver (16 tests in 11 packages: Anthropic,
  Azure OpenAI, Bedrock, Cohere, Google, Jina, Mistral, Ollama, OpenAI, Qwen, Voyage), each
  waiting for a key of its own provider on the machine. All of them now hand exactly their keys to
  `config.load({ sources: [testTool.source({...})] })`, as the `lazy.test.ts` files already did;
  `vi.stubEnv` stays only for a variable the provider's own library might read, in the tests that
  prove the client does not read it. No driver changed: none reads `process.env`. CONTRIBUTING
  ("Tests") has the rule.
- **Two live suites on one CPU model take turns** (llm-369, 2026-12-23; decided by the agent, not
  yet by the user). The tool round trips (llm-t80, llm-t86) took 116 to 117 s of the suite's
  120 s against `ly-ollama` (`qwen2.5:1.5b`, CPU). Measured on the server's own numbers, one
  round trip alone (two requests, model loaded, 1-minute load 13 to 48): 166 and 211 prompt
  tokens read in 1.5 to 1.7 s each, 20 and 18 tokens generated in 27 to 30 s and 23 to 25 s, so
  56 to 64 s; the load of the model (4.4 to 5.6 s, kept for 5 minutes) is paid once, by an earlier
  test. Where the time goes:
  - Generation runs at 1.3 to 1.5 s a token while reading the prompt runs at 100 tokens a second.
    Ollama gives a model as many threads as the container has processors (16, every processor of
    the Docker machine), and llama.cpp stalls at that count as soon as anything else runs. The
    same round trip with `options.num_thread` in the request: 8 or 12 threads 0.5 s and 0.3 s, 14
    threads 1.2 s and 0.6 s, 16 threads 35 s and 22 s. That is a setting of the server's model,
    not of a test: the catalog's model needs `PARAMETER num_thread 8` (a model made from
    `qwen2.5:1.5b` once, named in the `LLM_OLLAMA_MODEL` and `LLM_OPENAI_MODEL` of its Env block);
    the OpenAI-compatible API has no field for it, and the test container is not ours to change
    from a test. A change for leyyo/docker-compose, reported; not done here.
  - The server has one slot (`n_slots = 1`), and the Ollama file and the OpenAI file (at `/v1` of
    the same server) run at once, so every request waited behind one of the other file: 4 requests
    of about 29 s in each tool test, the 116 s seen.
  - Not the tokens asked for: the two answers are 20 and 18 tokens. A system prompt asking for one
    short sentence changed nothing (18 tokens), a reworded question gave 12; the tool definition
    costs 1.6 s of prompt. No prompt was changed, and no warm-up added.
  - What changed: `exclusive` of `LlmSuiteTarget` (the address of the server) and `LlmSuiteLock`: a
    folder in the temporary folder of the system with the lock and a ticket per waiter, the oldest
    first, taken in a `beforeEach` (its own limit, twice the test's, since it waits for one test of
    the other file) and given back in an `afterEach`; a lock or ticket of a process that is gone is
    ignored. Only the Ollama file and the OpenAI file when its base URL is the catalog's Ollama set
    it; every other provider runs as before, with the same 120 s.
  - The lock was not enough on a shared machine. With it a tool test is its own two requests,
    about 60 s on a calm machine; a recording run that began at a 1-minute load of 8 met other
    work (load 190), its requests took 46 to 70 s, and llm-t86 of the OpenAI file passed 120 s
    (two requests of 70 s and 50 s); one request was seen at 100 s. So the last step was taken
    too: `timeoutMs` of `LlmSuiteTarget`, a limit per target, set to 300 s by the two files of the
    catalog's Ollama only; `TIMEOUT_MS` of the suite stays 120 s for every other target. It can go
    again once the catalog's model runs on 8 threads (a round trip under a second, measured
    above).
  - Taken back on the same day by llm-376, below: `exclusive`, `LlmSuiteLock` and `timeoutMs` are
    gone.
- **The live Ollama tests run on `leyyo-test`; the lock and the 300 s are gone** (llm-376,
  2026-12-23; the removal decided by the agent, not yet by the user). The catalog got the test
  model `leyyo-test`: `qwen2.5:1.5b` with `PARAMETER num_thread 8` (leyyo/docker-compose,
  `LLM_OLLAMA_MODEL` and `LLM_OPENAI_MODEL` of its Env block). It is the model the two live files
  expect, and the default of the Ollama file; the base model on that container takes the 16
  processors of the Docker machine and generates at about 1.4 s a token.
  - Measured, one tool round trip alone (two requests, 166 and 210 prompt tokens, 20 and 18
    generated, model loaded): `qwen2.5:1.5b` 72.7 s (40.8 s and 31.9 s, `n_threads = 16` in the
    server's log); `leyyo-test` through `/api/chat` 0.52 to 0.54 s, through `/v1/chat/completions`
    0.54 s. The first request after a load adds 1.6 to 3.3 s.
  - `/v1` honours the thread count: the OpenAI-compatible API has no field for it, but the
    parameter is the model's, and a model loaded by a `/v1` request alone (unloaded before) logs
    `n_threads = 8` and answers as fast.
  - Both live files at the same time, no lock, 5 runs at a 1-minute load of 22 to 35: all passed
    (29 and 42 tests), 13 to 14 s of wall time a run, the 13 suite tests of a file 10.5 to 12.1 s
    together, the slowest test 5.3 s (a tool round trip that queued behind the other file's
    requests), against the 120 s of a test.
  - So `timeoutMs` and `exclusive` left the two files, and since nothing else used them they left
    `LlmSuiteTarget` too, with `LlmSuiteLock` and its tests (llm-t370 to llm-t373; the ids are not
    reused). leyyo is unpublished: removed, not deprecated. A server that does need turns gets
    them back from git history.
