<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██
░██░██
░██░██░█████████████
░██░██░██   ░██   ░██
░██░██░██   ░██   ░██
░██░██░██   ░██   ░██
░██░██░██   ░██   ░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 chat
🟩 embeddings
🟩 tools
🟩 stable

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: stable — follows semantic versioning from 1.0.

# @leyyo/llm

The LLM base of the Leyyo platform: named connections to LLM providers, chats with tools,
streaming, structured output, a tool loop and embeddings, one set of errors and a memory model
(`@leyyo/llm/testing`); the shared driver tests are in `@leyyo/llm-testing`. LLM providers are data sources (the leyyo `dsr`
rule): drivers extend `LlmBase`, their setups `LlmSetup`; the application attaches them and
injects them with `@InjectLlm`.

```ts
import { InjectLlm, type LlmBase } from '@leyyo/llm';
import { LlmMemory } from '@leyyo/llm/testing'; // the memory driver, for tests
import { LLM_OPENAI_CONFIG, LlmOpenai } from '@leyyo/llm-openai';

LlmOpenai.configure(LLM_OPENAI_CONFIG); // `main`, reads LLM_OPENAI_*, opens on its first call
LlmOpenai.named('summary').configure(LLM_OPENAI_CONFIG); // LLM_OPENAI_SUMMARY_*
LlmMemory.named('test').configure({ model: 'memory' }); // options, no environment

class AnswerService {
  @InjectLlm()
  accessor chat!: LlmBase;

  async answer(question: string): Promise<string> {
    const response = await this.chat.chat({
      system: 'You answer briefly.',
      messages: [{ role: 'user', content: question }],
    });
    return response.text;
  }
}
```

| Method   | What it does                                                                   |
| -------- | ------------------------------------------------------------------------------ |
| `chat`   | sends a chat, gives `{ text, toolCalls, finish, usage, output? }`              |
| `stream` | the same as text chunks, then one `done` chunk with the whole answer           |
| `run`    | runs the tools with `execute` until the model answers without one (`maxSteps`) |
| `embed`  | one vector per input text                                                      |
| `rerank` | the documents ranked by how well they fit a query, the best first              |
| `ping`   | a cheap call to the provider, never a chat (the health check)                  |

## Setup

`{Driver}.create(name?)` gives the setup; `main` is the default name. `.configure(...)` is
required and called once: the driver's options (`{ apiKey, model }`), or its config, read at
bootstrap: the FQN token (`LLM_OPENAI_CONFIG`), the config class or an arrow returning it. A
connection named other than `main` reads `LLM_{DRIVER}_{NAME}_*`. `.native(...)` gives the
library's own options (retries, `fetch`, credential providers); where it sets what the options
set, the options win and a warning is logged. `.attach()` adds the connection to `llms`.

A config reference the driver cannot read is a developer error with core's keys, the same in every
area: `leyyo.core.config.no-config` when the setup is built (`.attach()`, or the start for a setup
that is not attached) and the driver has no config, so it takes options only, or its config is not a
`@Config` class (for a name other than `main`); `leyyo.core.config.wrong-config` when the options
are read at start and the reference names another driver's config. Both carry `area` (`llm`) and
`name` (the connection) in their params; `wrong-config` adds `expected` and `actual`, the two config
classes.

Every driver's options extend `LlmOptions`, the defaults of its calls (`LlmConfig` holds their
keys for every driver's config):

| Option                | Key                                   | What it is                                                     |
| --------------------- | ------------------------------------- | -------------------------------------------------------------- |
| `model`               | `LLM_{DRIVER}_MODEL`                  | the model of a chat that names none                            |
| `embeddingModel`      | `LLM_{DRIVER}_EMBEDDING_MODEL`        | the model of an embedding that names none                      |
| `rerankModel`         | `LLM_{DRIVER}_RERANK_MODEL`           | the model of a reranking that names none                       |
| `maxTokens`           | `LLM_{DRIVER}_MAX_TOKENS`             | the most tokens of an answer                                   |
| `timeoutMs`           | `LLM_{DRIVER}_TIMEOUT_MS`             | how long a chat or an embedding may take (10 minutes)          |
| `streamIdleTimeoutMs` | `LLM_{DRIVER}_STREAM_IDLE_TIMEOUT_MS` | how long a stream may wait for its next event (2 minutes)      |
| `pingTimeoutMs`       | `LLM_{DRIVER}_PING_TIMEOUT_MS`        | how long the health check may take (15 seconds)                |
| `maxRetries`          | `LLM_{DRIVER}_MAX_RETRIES`            | the retries of the library (its own backoff)                   |
| `eager`               | `LLM_{DRIVER}_EAGER`                  | open at start, not on the first call (below); `LLM_EAGER` wins |
| `insecure`            | `LLM_{DRIVER}_INSECURE_REASON`        | `{ reason }`: the exception from the transport policy (below)  |
| `prices`              | (options only)                        | the prices of the models, for the `cost`                       |

The timeouts are generous ceilings that only stop a call from waiting forever (a half-open
connection, a server that stalls after its headers); they never cut normal work short (llm-t146).
Their defaults are `LLM_DEFAULT_TIMEOUT_MS` (10 minutes: long answers of reasoning models take
minutes), `LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS` (2 minutes without a chunk) and
`LLM_DEFAULT_PING_TIMEOUT_MS` (15 seconds, so the probe of an optional connection always comes back;
llm-t146); 0 turns one off. A stream is bounded only by its idle timeout, and only the wait for the
provider counts: the time the caller takes with a chunk never does (llm-t148). Every event the
provider's library gives resets it, also one without text (the arguments of a tool call, reasoning).
A keep-alive does not: the SDKs drop it before the driver sees it (the `ping` events of Anthropic, the
comment lines of server-sent events), so a model that is silent for longer than
`streamIdleTimeoutMs` but for keep-alives needs a higher one.
**Behaviour change (2026-12-24):** only events with text or reasoning did, so a long tool call failed
with `LlmTimeoutError` while its arguments still came in (llm-t384). The base races every
call against its timeout and aborts the request's signal; a driver also gives the timeout to its
library where the library has the same kind (the request `timeout` of OpenAI and Anthropic, the
`httpOptions.timeout` of Google for calls without streaming, `requestTimeout` of Bedrock for calls
without streaming; Mistral's is skipped by its SDK when a signal is given, Ollama has none).

`maxRetries` goes to each library as its own retry setting (the library's default when it is not
given, 0 turns it off): `maxRetries` of OpenAI and Anthropic, the `httpOptions` retry of Google,
`maxAttempts` of Bedrock, a backoff of about that many waits for Mistral (its SDK retries by
time); the Ollama library has none and refuses more than 0. There is no retry policy of the LLM
area: a shared retry is `@leyyo/util-retry` of util-mono, a retry that must survive a restart a
job of a queue.

Node's `fetch` (undici) has limits of its own below `timeoutMs`: 5 minutes for the headers of an
answer and 5 minutes between two parts of its body (`headersTimeout`, `bodyTimeout`). A chat without
streaming whose answer takes longer fails with them, whatever `timeoutMs` says. The base reads their
codes (`UND_ERR_HEADERS_TIMEOUT`, `UND_ERR_BODY_TIMEOUT`) in the error and its causes before the
driver maps it, whichever SDK wraps it: the call fails with `LlmTimeoutError` (the code in
`reason`), never `LlmUnavailableError`, so an optional connection is not marked down by one slow
call (llm-t292). An SDK that retries a connection error (OpenAI, Anthropic, Mistral with
`maxRetries` above 0) may send such a call again, billed twice: an answer that may take more than 5
minutes is asked as a stream (`stream()`), or with `maxRetries: 0`.

A call may name another model. Structured output (`output: { name, schema }`) is parsed into
`output`; a refusal of the model ends with `finish: 'content-filter'`, its text in `text` and no
`output`. A call that takes longer than its timeout fails with `LlmTimeoutError`; a stream
the caller leaves (`break`, `return()`, `throw()`) aborts the request of the provider, so it stops
generating, and an error the caller throws into it comes back unchanged; a stream that ends
without its final event (the finish reason, `message_stop`, ...) fails with `LlmProviderError`
`reason: 'truncated'` instead of giving a cut answer as finished. An
`LlmQuotaError` carries `retryAfterMs` when the provider says when to try again. A tool that
throws is logged, and the model gets `The tool failed.`, never the error's message (llm-t143). Tool
arguments that are not a JSON object (truncated, malformed) fail the answer with
`LlmOutputError`; no tool runs with `{}`.

### Transport policy

Since 2026-12-02 (common-1660) every driver reports the address its client calls to the transport
policy of `@leyyo/core` (`transportOf(options)` of the base, after the options and `.native(...)`,
read with `nativeOption(key)`), at attach for options given in code and when the config is read (at
start) for a config section: an address that leaves the machine without verified TLS (`http://` off
loopback) is refused (`leyyo.core.transport.refused`) unless the connection has
`insecure: { reason }` (`LLM_{DRIVER}_INSECURE_REASON`) or its host is in the trusted network of
the deployment (`TRANSPORT_TRUSTED_HOSTS`). The reason is required in `staging` and `production`;
every exception is warned about once and listed in the health output (`transport-exceptions`). The
providers' own addresses are `https`; a server on this machine (Ollama, vLLM, LM Studio on
`localhost`) needs nothing. The clients of `@leyyo/llm-ai-sdk` and `@leyyo/llm-langchain` are the
caller's, so they report nothing. TLS options inside `.native(...)` (a custom agent or `fetch`) are
not read.

## When a connection opens

A connection opens on its first call (`chat`, `stream`, `run`, `embed` or `ping`), not at start:
the driver loads its library or SDK and makes its client only then, so an application whose
connection is never called never loads the library, and a wrong key shows on that first call
(llm-t277, llm-t279).
Concurrent first calls share one open. The start still reads the config of every connection,
opened or not: a config that does not load stops it. A first open that fails gives the call the
error of the open, and the next call opens again.

A connection may be attached later than that: inside a bootstrap or a ready hook of the application
(a driver chosen by the config, loaded with `await import(...)`), or while the application runs.
`LlmHost` takes it in as it is attached, nothing to declare: its first call opens it, it has its
health check and closes at shutdown. During the start its config is checked and an eager one opened
before the application runs, so a wrong key or an unreachable server still stops the start (the
`ready` or `verify` hook `LlmHost.connectLate`); while the application runs such a failure is logged
as an error and the call fails (llm-t377 … llm-t379). `@OnBootstrap({ before: [LlmHost] })` is not
needed for it (it works too).

`LlmMemory` of `@leyyo/llm/testing` opens at start by default: it loads nothing and opens nothing
real, so a test reads its `native` right after the start. `.configure({ eager: false })` leaves it
for its first call, and `LLM_EAGER=false` still wins over both. A driver sets this in
`static defaultEager` (`false` on `LlmBase`, `true` on `LlmMemory`); a connection's own `eager`
wins over it.

`native` throws the developer error `leyyo.llm.not-open` while the connection is not open: await
`connect()` first, or read it after a first call. To open a connection at start:

```ts
LlmOpenai.configure(LLM_OPENAI_CONFIG); // with LLM_OPENAI_EAGER=true, or LLM_EAGER=true
LlmOpenai.named('summary').configure({ apiKey, model: 'gpt-5-mini', eager: true });
```

| Key                  | Default                          | What it does                                                                                   |
| -------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------- |
| `eager` (option)     | `false` (`true` for `LlmMemory`) | this connection opens at start                                                                 |
| `LLM_{DRIVER}_EAGER` | unset                            | the same, from the config of a connection (`LLM_OPENAI_EAGER`)                                 |
| `LLM_EAGER`          | unset                            | every LLM connection opens at start (`true`) or on its first call (`false`); it wins over both |

`LLM_EAGER` is read by `LlmAreaConfig` (FQN `LLM_AREA_CONFIG`, `leyyo.llm.LlmAreaConfig`; `LlmConfig`
holds the keys every driver's config shares). A driver re-exports its library only from its `/sdk`
subpath (`import { openai } from '@leyyo/llm-openai/sdk'`), so its main entry loads none.

### Connection scope

`connectionScope` of the options (`LlmOptions`, an `LlmConnectionScope`: `process`, `request`) says
how long the client lives: `process` (the default) opens it once (at bootstrap when a connection is
eager, else on its first call) and shares it with every call until shutdown, so `native` is one
object for the process. `request` is for runtimes that forbid reusing a socket across requests
(Cloudflare Workers): one client per request, so `native` belongs to the request that reads it and
is never kept in a field or across requests. `llm.connectionScope` tells the scope, once the config
is loaded for a connection that reads its config.

- It is given in code only (`.configure({ connectionScope })`): no driver config reads it, since it
  follows the runtime, not the deployment.
- Every driver runs `process` only today, `LlmMemory` included. `request` on one is the developer
  error `leyyo.llm.unsupported-scope`, never ignored: at `.attach()` for options in code, or at
  start when a driver turns the values of its config into options that ask for it (llm-t288). A
  driver that runs per request adds `request` to its `connectionScopes`.
- A request connection never opens at start: `eager: true` with it is the developer error
  `leyyo.llm.eager-request` at `.attach()`, `LLM_EAGER=true` the same error at start, and a driver's
  `defaultEager` is ignored under it (llm-t289).

**Behaviour change (2026-12-24):** a shared first open that runs into `CONNECTIONS_OPEN_TIMEOUT_MS` of
`@leyyo/core` ends at once, so the next call opens again; it used to wait for the hung open. A client
that still opens later is closed (llm-t385).

## Messages, reasoning and caching

A user message holds text, images (`{ type: 'image', mediaType, data }` inline, or
`{ type: 'image', url }`), files (`{ type: 'file', mediaType, data | url, name? }`: PDFs and
other documents) and recordings (`{ type: 'audio', mediaType, data | url }` of an `audio/*`
type). The base checks every part and refuses, with the developer error
`leyyo.llm.not-supported`, what the driver cannot pass on, by its flags:

| Flag                 | What the driver takes                                  |
| -------------------- | ------------------------------------------------------ |
| `hasImageUrls`       | images by URL                                          |
| `fileTypes`          | the media types of files (`application/pdf`, `text/*`) |
| `hasFileUrls`        | files by URL                                           |
| `audioTypes`         | the media types of recordings (`audio/wav`, ...)       |
| `hasAudioUrls`       | recordings by URL                                      |
| `hasReasoning`       | `reasoning: { effort }` (`low`, `medium`, `high`)      |
| `hasReasoningBudget` | `reasoning: { budgetTokens }` (at least 1024)          |
| `hasPromptCache`     | `promptCache: true`                                    |
| `hasEmbeddings`      | `embed`                                                |
| `hasRerank`          | `rerank` (Cohere, Voyage, Jina)                        |
| `hasChat`            | `chat`, `stream`, `run` (not Voyage, Jina)             |

| Driver       | Image URLs | Files                      | File URLs        | Reasoning      | Budget | Cache     |
| ------------ | ---------- | -------------------------- | ---------------- | -------------- | ------ | --------- |
| OpenAI       | yes        | PDF                        | `responses` only | effort         | no     | automatic |
| Azure OpenAI | yes        | PDF                        | `responses` only | effort         | no     | automatic |
| Qwen         | yes        | none                       | no               | thinking       | yes    | automatic |
| Anthropic    | yes        | PDF, text                  | yes (PDF)        | thinking       | yes    | markers   |
| Google       | yes        | PDF, `text/*`              | yes              | thinking       | yes    | automatic |
| Mistral      | yes        | PDF                        | yes              | effort         | no     | no        |
| Cohere       | yes        | none                       | no               | thinking       | yes    | no        |
| Bedrock      | no         | PDF, CSV, Word, Excel, ... | no               | Anthropic only | yes    | markers   |
| Ollama       | no         | none                       | no               | `think`        | no     | automatic |
| Memory       | yes        | every type                 | yes              | yes            | yes    | yes       |

| Driver       | Audio                                            | Audio URLs |
| ------------ | ------------------------------------------------ | ---------- |
| OpenAI       | wav, mp3 (Chat Completions; none on `responses`) | no         |
| Azure OpenAI | wav, mp3 (Chat Completions; none on `responses`) | no         |
| Qwen         | wav, mp3 (Qwen-Omni)                             | yes        |
| Anthropic    | none                                             | no         |
| Google       | WAV, MP3, AIFF, AAC, OGG, FLAC                   | yes        |
| Mistral      | WAV, MP3, FLAC, OGG (Voxtral)                    | no         |
| Bedrock      | AAC, FLAC, M4A, MP3, OGG, Opus, PCM, WAV, WebM   | no         |
| Ollama       | none                                             | no         |
| Memory       | every `audio/*` type                             | yes        |

`reasoning` asks a reasoning model to think first, by an effort or a budget of tokens (not both;
a provider of budgets gets the budget of an effort, `LLM_REASONING_BUDGETS`). The reasoning comes
back as `reasoning` of the answer, as `reasoning` chunks of a stream, and as reasoning parts of
its message, which carry the provider's signature back with the next chat where the provider
needs it (Anthropic, Bedrock). `promptCache: true` caches the prefix of the prompt (the system
prompt, the tools and every message but the last): with markers where the provider needs them
(Anthropic `cache_control`, Bedrock `cachePoint`), as it is where the provider caches on its own.

The usage has `inputTokens` and `outputTokens`, and where the provider gives them
`cachedInputTokens` and `cacheWriteTokens` (of the input) and `reasoningTokens` (of the output).
With `prices` in the options (per million tokens: `input`, `output`, `cachedInput?`,
`cacheWrite?`), the usage of a priced model has its `cost`:

```ts
LlmOpenai.configure({
  apiKey,
  model: 'gpt-5-mini',
  prices: { 'gpt-5-mini': { input: 0.25, output: 2, cachedInput: 0.025 } },
});
```

## Reranking

`rerank({ query, documents, topN?, model?, signal? })` ranks texts by how well they fit a query,
the second step of a search: the vector store finds a hundred candidates, the reranker puts the
best ten first.

```ts
const ranker = LlmVoyage.create('ranker').configure(LLM_VOYAGE_CONFIG).attach();
const { results } = await ranker.rerank({ query: 'bike for kids', documents, topN: 10 });
// [{ index: 4, score: 0.91, document: '...' }, ...]
```

Each result has the document's place in the request (`index`), its `score` (higher is better, on
the provider's scale) and the text. The model is the request's, else `rerankModel` of the options;
`topN` keeps the best ones only. A driver without reranking refuses with `leyyo.llm.no-rerank`
(`hasRerank` is `false`). The providers of embeddings and reranking only (Voyage, Jina) do
not chat: `hasChat` is `false`, and `chat`, `stream` and `run` refuse with `leyyo.llm.no-chat`.

Their drivers build on `LlmHttpBase`: the API called with `fetch` and no library, the API key as
a bearer token, `.native({ baseUrl, headers, fetch })`, an HTTP error status mapped like every
driver's (`statusClassOf`) with `LlmHttpStatusError` (`status`, `path`, `providerMessage`) as its
cause, every call sent once (`maxRetries` above 0 stops `connect`), and a health check that embeds
or reranks `ping` on the connection's model.

## Zod schemas

The parameters of a tool and the schema of structured output take a zod schema of
`@leyyo/rule-zod` as well as JSON Schema. The base turns it into JSON Schema for the provider
(`z.toJSONSchema`; a type it cannot hold, such as `z.date()` or `z.bigint()`, is refused with
`leyyo.llm.invalid-request`), validates the arguments of a tool before `run` calls its `execute` (arguments
that do not fit go back to the model as a failed tool result with the violations, so it can call
again), and validates `output` (a misfit is `LlmOutputError` with the `ValidationError` as its
cause):

```ts
import { z } from '@leyyo/rule-zod';

const Weather = z.object({ city: z.string() });
const tool: LlmToolHandler<z.output<typeof Weather>> = {
  name: 'get_weather',
  description: 'The weather of a city',
  parameters: Weather,
  execute: ({ city }) => weatherOf(city),
};
const { response } = await llm.run({ messages, tools: [tool] });
```

The memory implementation is `LlmMemory` of `@leyyo/llm/testing`: it has no config, so `.configure(...)` takes
only options (with `models` and `dimensions`); it gives the replies pushed to `native.replies`,
answers on its own otherwise, and keeps every prompt in `native.prompts`. It opens at start
(`LlmHost`), so a test pushes its replies right after the start, before the first call; with
`eager: false` (or `LLM_EAGER=false`) it opens on its first call like a driver, and `native`
throws until then.

## Hooks

The application attaches hooks that are told when a connection opens and closes (`docs/hooks.md`
of leyyo/common-mono):

```ts
llms.hook({ opened: (e) => registry.add(e), closed: (e) => registry.remove(e) }); // an LlmHook
llms.hook(httpHookTransport(client), { digestKey: { id: 'k1', secret } }); // or a transport
```

- `opened` (channel `llm.opened`), after a connection opened: `area` (`llm`), `tech`, `name`, the
  driver class, how `.configure(...)` was given (and the config's FQN, prefix and key sources), the
  resolved options in `fields`, `omitted`, `hasNative` and `openedAt`. A `@Secret()` field of the
  driver's config (the API keys, the AWS secrets) goes out as an HMAC-SHA256 digest with the
  `digestKey`, never in clear (llm-t304); without a key it is left out and named in `omitted`, as
  objects only code gives are (llm-t246).
- `closed` (channel `llm.closed`), after it closed: `area`, `tech`, `name`, `closedAt` and `openMs`.
- Hooks run after the work, never awaited by it; a failing hook is logged and dropped (llm-t305).
  Nothing is built while no hook is attached. Only the application attaches (`attachGuard`). Memory
  connections report too.

A hook is attached at three levels (`docs/hooks.md` of leyyo/common-mono, section 1.1):

| Level             | Call                                                          | Reaches                        |
| ----------------- | ------------------------------------------------------------- | ------------------------------ |
| every data source | `sourceHooks.hook(h, { override? })` of `@leyyo/core`         | every connection of every area |
| the LLM area      | `llms.hook(h, { override? })`                                 | every LLM connection           |
| one connection    | `LlmOpenai.create('summary').configure(...).hook(h).attach()` | that connection only           |

A connection without hooks of its own sends to every default (every data source, then `llms`). A
connection with hooks of its own sends only to them, unless a default was attached with
`override: true`: that one takes its events and its own hooks are skipped. `.hook(...)` of a setup
may be called several times, each call adding a hook.

## Optional connections

Every connection is required: an eager one that cannot open at start stops the start, and one
that opens on its first call fails that call with the error of its open (the next call tries
again). A provider the application can run without says so where it is defined:

```ts
LlmOllama.named('local').configure(LLM_OLLAMA_CONFIG).optional();
```

Most providers are API clients that open without a call, so an optional one usually goes down
later: a call that fails with `LlmUnavailableError` marks it down (a timeout, `LlmTimeoutError`,
and refused credentials, `LlmAuthenticationError`, do not),
logged once (`connections` of `@leyyo/core`), and a `ping` is tried in the background; its
calls (`chat`, `stream`, `embed`) fail at once with `LlmUnavailableError` until it answers,
logged once too. One that cannot open (at start or on its first call) is handled the same way. Its health check
shows `required: false`, and `usedBy` lists the classes that inject it (`@InjectLlm`).

## Health and metrics

`LlmHost` gives every connection a non-critical health check, `llm-<name>` (`ping()`), in
`healthChecks` of `@leyyo/core`; while an optional connection was never opened the check does not
run and answers `UP` with `{ connection: 'idle' }`, so readiness does not wait for a first call. A
required one (the default) is opened by its check, so a server that is down reads `DOWN` before the
first call (llm-t277).
`llmMetrics` measures through `metricFactory` of `@leyyo/core`; they reach the infra endpoints when
the application has imported `@leyyo/app-infra`, which plugs itself into the core (`@leyyo/llm`
never depends on it; llm-t306). Tests read both from the recorder of `testTool.infra()`
(`@leyyo/core/testing`).

| Metric                           | Labels                        |
| -------------------------------- | ----------------------------- |
| `llm_operations_total`           | `connection`, `op`, `result`  |
| `llm_operation_duration_seconds` | `connection`, `op`            |
| `llm_tokens_total`               | `connection`, `model`, `kind` |
| `llm_cost_total`                 | `connection`, `model`         |

`op` is `connect`, `ping`, `chat`, `stream`, `embed` or `rerank` (`run` counts as its chats); `kind` is
`input` or `output`; `llm_cost_total` adds up the `cost` of the priced models. The labels never hold
a prompt, an answer or a tool argument (llm-t307).

## Testing

`@leyyo/llm-testing` exports `llmSuite(file, { attach, unknownModel?, gaps? })`, the shared suite
every driver runs. A driver's tests read their keys with `testTool.envOf('LLM_OPENAI')` of
`@leyyo/core/testing` (`{ apiKey, model, ... }` of `LLM_OPENAI_API_KEY`, `LLM_OPENAI_MODEL`, ...),
and a driver's suite runs only when its keys are set. The tests without an account answer in place
of a provider's API with `testKit.httpServer(handler)` of `@leyyo/test`.
