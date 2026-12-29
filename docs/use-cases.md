# Use cases

The reasons behind features, written down when they were decided, so the examples, the tutorials
and the getting-started guide (Phase 6 of `todo.md` of leyyo/common-mono) can tell the story behind
each API. One section per feature: the situation, what NestJS offers, what Leyyo offers, what it
brings and why it is shaped this way.

## One API over nine providers (2026-11-07)

**Situation.** A team starts with OpenAI, then a customer wants Azure OpenAI in its own region,
another wants Bedrock, the developers want a local model on Ollama, and the cheap summaries should
go to Gemini. Every provider has its own SDK, its own message shape, its own way of tools,
structured output, reasoning and usage, and its own errors.

**In NestJS.** `@nestjs/ai` (1.1.0) registers models by name and calls them through `AiService`:
`generateText()`, `streamText()`, `generateObject()`, `embed()` and `embedMany()`, with retries,
fallback models, budgets and usage events. It builds on the AI SDK and its provider packages, so it
reaches more providers than Leyyo does today; LangChain, used directly, has far more integrations.
What it does not have: the capabilities of a connection in code, health checks and metrics, error
classes with the status of the failure, and reranking.

**What Leyyo offers.** `@leyyo/llm` is the base; each provider is a driver (`@leyyo/llm-openai`,
`-azure-openai`, `-qwen`, `-anthropic`, `-google`, `-mistral`, `-bedrock`, `-ollama`). Every driver
chats, streams, calls tools, gives structured output, runs the tool loop and makes embeddings with
the same request and answer:

```ts
import { LlmOpenai } from '@leyyo/llm-openai';

const chat = LlmOpenai.create('chat')
  .configure({ apiKey, model: 'gpt-5-mini', embeddingModel: 'text-embedding-3-small' })
  .attach();

const answer = await chat.chat({
  system: 'You answer briefly.',
  messages: [{ role: 'user', content: 'What is the capital of France?' }],
  reasoning: { effort: 'low' },
});
// { model, message, text, toolCalls, finish, usage, output? }

const { vectors } = await chat.embed({ inputs: ['a text', 'another'] });
```

**What it brings.**

- Changing the provider is a change of the setup line, not of the code that chats.
- One `reasoning` setting (`effort` or `budgetTokens`) and one `promptCache: true`, mapped to each
  provider's own form (Anthropic's `cache_control`, Bedrock's `cachePoint`, ...).
- One shape of usage (`inputTokens`, `outputTokens`, cached and reasoning tokens) and finish
  (`stop`, `length`, `tool-calls`, `content-filter`, `other`) on every provider.
- Everything the base does not cover stays reachable through the driver's own client (`native`).

**Why it is shaped this way.** The drivers are model providers, not agent frameworks: the tool loop
lives in the base and runs on every driver. Qwen and Azure OpenAI speak OpenAI's protocol, so they
extend `LlmOpenai`, but each has its own config (`LLM_QWEN_*`, `LLM_AZURE_OPENAI_*`) because they
are other providers with other keys. Agent frameworks, prompt templates, conversation memory and
retrieval stay out; vectors go to leyyo/vector-mono.

**llm-u18**

## Named connections with DI, lifecycle and config (2026-11-08)

**Situation.** A service has a cheap model for summaries and a strong one for answers, maybe on two
accounts. The keys come from the environment in production and from code in tests. The clients
should exist before the first request and be closed on shutdown, and a provider that is down
should not stop the service from starting.

**In NestJS.** `AiModule.forRoot({ models })` of `@nestjs/ai` names the models, `@InjectModel(name)`
injects one, and an unknown name fails the start. The injected model is the provider's own, without
the timeouts, fallbacks and usage events of `AiService`. Keys and addresses are given to the
provider package, in `forRootAsync` with `ConfigService`.

**What Leyyo offers.** A connection is attached under a name, configured from options or from its
driver's on-demand config (`LLM_{DRIVER}_*`), opened on its first call (at start when it is
eager) and closed at shutdown by `LlmHost`, and injected lazily:

```ts
import { InjectLlm, type LlmBase } from '@leyyo/llm';
import { LLM_OPENAI_CONFIG, LlmOpenai } from '@leyyo/llm-openai';

LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach(); // `main`, from LLM_OPENAI_*
LlmOpenai.create('summary').configure({ apiKey, model: 'gpt-5-mini' }).optional().attach();

class ReportService {
  @InjectLlm('summary')
  accessor llm!: LlmBase;

  async summarize(text: string): Promise<string> {
    return (await this.llm.chat({ messages: [{ role: 'user', content: text }] })).text;
  }
}
```

**What it brings.**

- No hand-written factory, token or shutdown hook per model; `@InjectLlm(LlmOpenai, 'summary')`
  types the connection with its driver.
- `connect` makes no call, so a provider that is down never stops the start; `.optional()` lets
  the service run without the connection and retries it in the background.
- No driver reads `process.env` behind the config: every value goes to the library explicitly,
  and the fields that say where and as whom a call goes (keys, endpoints) are sealed while
  running.
- `llms.hook(...)` tells hooks when a connection opened or closed, the API keys as digests.

**llm-u19**

## One set of errors and timeouts that always end (2026-11-15)

**Situation.** A provider is overloaded, a key is revoked, a quota runs out, a model answers
something that is not JSON, or a stream stalls after its headers and hangs forever. Each SDK throws
its own error classes for these, and some never time out a stalled body.

**In NestJS.** `@nestjs/ai` limits every try (60 seconds by default) and the wait between two chunks
when `chunkTimeout` is set. Every provider's failure is an `AiModelError` with the attempts and the
cause. Refused credentials, a quota and an unavailable provider are told apart by the status code of
the AI SDK's error in the cause, and a route answers 500 until an exception filter maps it.

**What Leyyo offers.** Every driver maps its library's errors to the same classes:
`LlmUnavailableError` (503), `LlmTimeoutError` (504), `LlmQuotaError` (429, `retryAfterMs` in its
params),
`LlmAuthenticationError`, `LlmRequestError`, `LlmOutputError`, `LlmStepLimitError`,
`LlmCancelledError`, `LlmProviderError`. Every call has a ceiling: `timeoutMs` (10 minutes),
`streamIdleTimeoutMs` (2 minutes per chunk) and `pingTimeoutMs` (15 seconds).

```ts
try {
  for await (const chunk of chat.stream({ messages, signal })) {
    if (chunk.type === 'text') write(chunk.text);
  }
} catch (e) {
  if (e instanceof LlmQuotaError) return later(e.params.retryAfterMs);
  throw e;
}
```

**What it brings.**

- One `catch` for nine providers; the front end recognizes the error by its class name.
- A stalled stream ends with `LlmTimeoutError`; a stream cut halfway by a proxy is
  `LlmProviderError` with `reason: 'truncated'`, never a cut answer reported as `stop`.
- A caller that leaves the stream (`break`) aborts the request, so the provider stops generating
  and billing.
- The idle timer runs only while waiting for the provider, so a slow consumer never aborts a
  healthy stream.

**Why it is shaped this way.** None of the libraries bounds a call that stalls after its headers on
its own, so the base races every call and aborts its signal. The limits are generous ceilings, not
tuning: they only stop waiting forever. A timeout never marks an optional connection down; one
slow call says nothing of the provider.

**llm-u20**

## A tool loop with checked arguments (2026-11-13)

**Situation.** The model calls `get_weather`, the code runs it, sends the result back, and the model
may call again. The arguments may be truncated, may not fit the schema, or the tool may throw with a
message that holds private data.

**In NestJS.** `generateText()` of `@nestjs/ai` runs the loop on every provider, `maxSteps` 10 by
default. A tool is a provider method with `@AgentFunction()`: its arguments are checked against its
schema, and guards, interceptors, pipes and exception filters run around the call. When the steps
run out while the model still asks for tools, the call answers what it has, with
`finishReason: 'tool-calls'`.

**What Leyyo offers.** `run` sends the chat, runs every called tool that has `execute`, sends the
results back, and stops when the model answers without tools, calls a tool without code, or after
`maxSteps` (10) with `LlmStepLimitError`. A zod schema of `@leyyo/rule-zod` checks the arguments
before `execute` sees them:

```ts
import { z } from '@leyyo/rule-zod';
import type { LlmToolHandler } from '@leyyo/llm';

const Weather = z.object({ city: z.string(), days: z.number().int().min(1) });

const weather: LlmToolHandler<z.output<typeof Weather>> = {
  name: 'weather',
  description: 'The weather of a city',
  parameters: Weather,
  execute: ({ city, days }) => forecastOf(city, days),
};

const { response, steps, usage } = await chat.run({ messages, tools: [weather] });
```

**What it brings.**

- Arguments that don't fit the schema never reach `execute`; the model gets every violation with
  its path and can call again.
- A tool that throws is logged and sent back as `The tool failed.`: its message never reaches the
  provider.
- Arguments a driver cannot read as JSON fail with `LlmOutputError`, so no tool runs with `{}`.
- The same zod schema validates structured output (`output: { schema }`); a misfit is
  `LlmOutputError` with the `ValidationError` as its cause.

**llm-u21**

## Refused, never dropped (2026-11-13)

**Situation.** An application sends an image by URL, a PDF or a recording to a model, or asks for
reasoning or prompt caching. A provider that cannot take one of them often ignores it silently, and
the answer is wrong without anyone knowing why.

**In NestJS.** `@nestjs/ai` leaves it to the AI SDK's provider packages: some throw
`UnsupportedFunctionalityError` at call time, others answer with a warning. Nothing in code tells
what a model takes.

**What Leyyo offers.** Each driver declares what it takes with the flags of `LlmBase`
(`hasImageUrls`, `fileTypes`, `hasFileUrls`, `audioTypes`, `hasAudioUrls`, `hasReasoning`,
`hasReasoningBudget`, `hasPromptCache`, `hasEmbeddings`), and the base refuses the rest with
`leyyo.llm.not-supported` before the call.

```ts
if (llm.audioTypes.includes('audio/wav')) {
  await llm.chat({
    messages: [{ role: 'user', content: [{ type: 'audio', mediaType: 'audio/wav', data }] }],
  });
}
```

**What it brings.**

- A missing capability fails loudly in development, not as a wrong answer in production.
- Code can choose a path by the flags instead of by the provider's name.
- Images, files and recordings are message parts of the base; each driver maps them to its
  provider (OpenAI `input_audio`, Gemini `inlineData`, Bedrock `audio` blocks, ...).

**llm-u22**

## Cost, metrics and health per connection (2026-11-13)

**Situation.** Finance asks what the summaries cost last month, per model. Operations want to know
when a provider is slow or failing.

**In NestJS.** A model's `pricing` in `@nestjs/ai` gives every answer a `cost`, `onUsage` receives
the tokens and the cost of every model call, and a `budget` limits one call. Prometheus counters and
a Terminus health indicator per provider are the team's code.

**What Leyyo offers.** `prices` in the options (per million tokens) gives every answer a `cost`, and
`run` adds up the usage of its steps. With `@leyyo/app-infra` loaded, `LlmHost` registers a
non-critical health check `llm-<name>` (`UP` with `{ connection: 'idle' }` until the connection
first opens) and the metrics `llm_operations_total`,
`llm_operation_duration_seconds`, `llm_tokens_total` and `llm_cost_total`.

```ts
LlmOpenai.create('summary')
  .configure({ apiKey, model: 'gpt-5-mini', prices: { 'gpt-5-mini': { input: 0.25, output: 2 } } })
  .attach();
```

**What it brings.**

- Cost per connection and model on a dashboard without code.
- Labels never hold a prompt, an answer or a tool argument.
- `ping` checks the provider and the credentials with a cheap call (listing the models), never a
  chat.

**llm-u23**

## A memory model and a shared suite (2026-11-08)

**Situation.** Tests of a service that chats must not call a paid provider, and a new driver must
behave like the others in the small things: cut answers, cancelled calls, unknown models, a closed
connection.

**In NestJS.** `FakeModel` of `@nestjs/ai/testing` answers in the process, in text, tool calls,
objects, errors and streams, and records what it was sent; the settings, retries and tools around it
run as in production. A shared suite that every provider integration must pass does not exist.

**What Leyyo offers.** `LlmMemory` (`@leyyo/llm/testing`) answers in the process: first the replies pushed to
`native.replies`, then on its own (JSON of the schema, a call of a forced tool, the user's text),
and it keeps every prompt in `native.prompts`. `llmSuite` of `@leyyo/llm-testing` is the suite every
driver runs, against the memory model and against the real provider when its keys are set.

```ts
const llm = LlmMemory.create('summary').configure({ model: 'memory' }).attach();
await new LlmHost().connect(); // the start: LlmMemory opens there
llm.native.replies.push('A short summary.');
// ... call the service ...
assert.equal(llm.native.prompts.length, 1);
```

**What it brings.**

- Services are tested with the same `LlmBase` they use in production, attached under the same
  name.
- Every driver passes the same checks: ping, chat, a cut answer, a stream, tools, the loop,
  structured output, embeddings, cancel, a closed model, zod tools and output.
- Each driver also has offline tests on a fake HTTP server of its API.
- Two files run the suite against one local model side by side (Ollama, and the OpenAI driver at
  its `/v1`): the catalog's `leyyo-test`, held to 8 threads, answers a tool round trip in half a
  second.
- The suites against the real providers (OpenAI, Qwen, Anthropic, Google, Mistral, Bedrock, Azure
  OpenAI) are written but not yet run on accounts (todo [1], `acc`).

**llm-u24** llm-t286

## Bridges to LangChain and the Vercel AI SDK (2026-11-13)

**Situation.** A team wants LangChain's retrievers or the AI SDK's `streamText` and UI helpers, but
keep the connections, keys, errors and metrics of the service in one place.

**In NestJS.** `@nestjs/ai` is built on the AI SDK: its models are the AI SDK's own, and
`streamText()` can answer the UI message stream of the AI SDK's UI helpers. LangChain is used
directly, with its own setup of the provider next to the application.

**What Leyyo offers.** `@leyyo/llm-langchain` turns any Leyyo connection into a LangChain chat
model and embeddings; `@leyyo/llm-ai-sdk` into an AI SDK language model, embedding model and
provider.

```ts
import { LeyyoChatModel } from '@leyyo/llm-langchain';
import { LeyyoProvider } from '@leyyo/llm-ai-sdk';
import { createProviderRegistry } from 'ai';

const model = new LeyyoChatModel({ llm: 'summary' });
const registry = createProviderRegistry({ leyyo: new LeyyoProvider({ llm: 'summary' }) });
```

**What it brings.**

- The frameworks' ecosystems on top of connections the service already manages.
- One place for keys, timeouts, prices, health and metrics, whichever framework calls.
- What an adapter cannot map is refused with a `DeveloperError`, not dropped.

**llm-u25**

## Computer use of OpenAI (2026-11-14)

**Situation.** An agent should click through a web page: the model asks for actions, the
application runs them and sends back a screenshot.

**In NestJS.** `@nestjs/ai` has nothing of its own for it; the team uses OpenAI's SDK directly, or
tools such as Stagehand or browser-use.

**What Leyyo offers.** Computer use is a tool of one provider, so it lives in its driver.
`computerUse: { displayWidth, displayHeight, environment }` of `@leyyo/llm-openai` (Responses API)
adds the tool; a computer call comes back as a tool call named `openaiComputer.toolName`, and
`openaiComputer.resultOf(call, screenshot, acknowledged)` makes its result. `run` stops at a
computer call, and the application drives the computer.

**What it brings.**

- The computer calls go through the same chat and tool loop as everything else.
- The reasoning items keep their ids and go back in the order the API needs.
- The driver stays light; nothing of a browser is installed with it.

**llm-u26**

## Driving the computer: `@leyyo/llm-computer` (planned, todo [6])

**Situation.** Every team that uses computer use writes the same part: take a screenshot, click,
type, scroll, for the actions of the model.

**In NestJS.** Stagehand, browser-use or code by hand around Playwright.

**What Leyyo offers.** Planned: a workspace that runs the actions of the computer calls of
`@leyyo/llm-openai` and takes the screenshots (Playwright for the `browser` environment), and gives
`run` a handler for them, so the loop no longer stops at a computer call. It is not built yet.

**What it brings.**

- Computer use end to end in a few lines, once it exists.
- The browser stays an opt-in dependency of its own package.

**llm-u27**

## A model library loaded only when the service calls a model (2026-11-27)

**Situation.** A service has an OpenAI connection for answers and a Bedrock one for embeddings,
but most of its pods (workers, jobs, the admin API) never call a model. Each pod still loads the
OpenAI library and the AWS SDK at start and builds both clients.

**In NestJS.** The models of `@nestjs/ai` are given to `AiModule` as objects, so the provider
packages are imported and their models built at start; making one lazy is a factory written by hand,
or `LazyModuleLoader` for a whole module.

**What Leyyo offers.** A connection opens on its first call (`chat`, `stream`, `run`, `embed`,
`ping`), and its driver loads its library only then; concurrent first calls share one open, and a
failed open is tried again by the next call. The start still reads the config of every connection.
The health check answers `UP` with `{ connection: 'idle' }` until the first open. `eager: true`,
`LLM_{DRIVER}_EAGER` or `LLM_EAGER` (for every connection, it wins) opens a connection at start
instead. The library itself comes from the driver's `/sdk` subpath:

```ts
import { openai } from '@leyyo/llm-openai/sdk';
```

**What it brings.**

- Pods that never call a model load no model library.
- A config mistake still stops the start; only the provider's answer waits for the first call.
- A connection attached later than the start of `LlmHost` (inside a bootstrap or a ready hook of the
  application, or while it runs) joins the same way, nothing to declare: its config is checked, its
  first call opens it, an eager one opens at once, and it closes at shutdown (2026-12-23).
- Operations open every connection at start with one key, without a code change.
- The memory model of the tests (`LlmMemory`) opens at start, as it loads nothing: a test pushes
  its replies to `native.replies` right after the start. `eager: false` or `LLM_EAGER=false`
  leaves it for its first call, to test the lazy path.

**llm-u285** llm-t277, llm-t278, llm-t279, llm-t280, llm-t281, llm-t282, llm-t283, llm-t284, llm-t286, llm-t377, llm-t378, llm-t379

- `connectionScope` (`process`, `request`) is in the options already, so a driver that opens a
  client per request on an edge runtime comes later without changing the API; the open on the
  first call stays as it is.

**llm-d290** llm-t288 — `connectionScope: 'request'` on a driver that runs `process` only: refused
at attach, or at start when the options come from a config, never ignored.

**llm-e291** llm-t289 — A driver that lists `request` in its `connectionScopes` runs per request, a
connection of that scope still opens on its first call, and it is never eager (`eager: true` and
`LLM_EAGER=true` are refused).

## At parity with NestJS

Retries go to each library's own retry (`maxRetries`); a shared retry policy comes from
`@leyyo/util-retry` and a durable one is a queue job. Extra OpenAI-compatible servers (DeepSeek,
Groq, xAI, Together, vLLM, LM Studio) run through `@leyyo/llm-openai` with a `baseUrl`, as they do
with the OpenAI SDK in any framework.

**llm-u28**

## A compatible provider by name: `preset` (2026-12-18)

**Situation.** Velo's support bot answers on Groq for speed and falls back to DeepSeek; each needs
the address of its OpenAI-compatible API, copied from the provider's docs into every service's
config.

**In NestJS.** `@nestjs/ai` reaches these providers through `@ai-sdk/openai-compatible`:
`createOpenAICompatible()` with the name, the address and the key of each, or through a provider's
own AI SDK package.

**What Leyyo offers.** `preset: 'groq'` (`LLM_OPENAI_PRESET=groq`) on `@leyyo/llm-openai` gives the
address of the provider's API (`deepseek`, `groq`, `openrouter`, `together`, `xai`); `baseUrl` or
`.native(...)` still win, and an unknown name stops the start.

**What it brings.** The key and the model are all a service sets for a known provider; a typo in
the name fails at start, not at the first call.

**llm-u315** llm-t312, llm-t313, llm-t314

## The service's handlers as MCP tools (2026-12-18)

**Situation.** Velo's support team wants its assistant (Claude Desktop, an IDE agent, an agent of
its own) to look up orders and open refunds through the same service the web app calls, with the
same checks: the same input rules, the same permissions, the same audit interceptor. Writing a
second set of tool functions next to the routes means a second place where a check can be
forgotten.

**In NestJS.** `@nestjs/mcp` (1.1.0) serves provider methods marked with `@Tool()`, `@Resource()`
and `@Prompt()` over Streamable HTTP and stdio, with OAuth and scopes on the HTTP endpoint. Guards,
interceptors, pipes and exception filters run around a tool as around a route. The input schema is
written for the tool, in zod or another Standard Schema library; a DTO class of the route is not its
schema.

**What Leyyo offers.** `@leyyo/llm-mcp`: `@McpTools()` on a class and `@Tool({ description })` on
its methods. The input schema the model sees is the JSON Schema of the method's `@Input` DTO, and a
call runs the handler's whole pipeline: request checks, input pipeline, input checks,
interceptors, output whitelist. `McpToolServer` answers Streamable HTTP (`handle(request)` on its
own, `answer(ctx)` inside a route of `@leyyo/server`, behind the route's own `@Authenticate`) and
any SDK transport (`connect`, stdio included).

**What it brings.**

- One DTO describes the route's body, the OpenAPI document and the tool's arguments.
- A refused input or a failed check comes back to the model as a tool error it can read (the
  core's error answer), not as a crash of the session.
- The headers of the MCP request reach the checks of every tool call (`CALL_REQUEST`), so an
  agent calls with the user's token and gets the user's permissions.

**Why it is shaped this way.** Tools are handlers of a context of their own (`mcp`), so a
middleware states that it runs there, as it does for `grpc` or `ws`. The HTTP transport is
stateless: every request is answered on its own, so the service scales out without sticky
sessions; a client that needs sessions or server-sent events uses `connect` with a transport of
sessions.

**llm-u326** llm-t316, llm-t317, llm-t318, llm-t319, llm-t320, llm-t321, llm-t322, llm-t323,
llm-t324, llm-t327, llm-t328

## The service as an A2A agent, and other agents as callers (2026-12-18)

**Situation.** Velo's procurement agent (another team, another stack) needs quotes from the
orders service, and the orders service wants to ask the carriers' agents for delivery dates. MCP
connects a model to tools; agents of different owners talk to each other over Agent2Agent (A2A):
an agent card tells what an agent can do, and tasks carry the work.

**In NestJS.** Nest has no A2A package; a team mounts the A2A SDK's Express handlers next to Nest
and writes an executor by hand, outside Nest's guards, pipes and interceptors.

**What Leyyo offers.** `@leyyo/llm-a2a` serves the same `@Tool` methods (`@leyyo/llm-mcp`) as the
skills of an agent: `A2aAgentServer.handle(request)` answers the card at
`/.well-known/agent-card.json` and the JSON-RPC calls, streaming included. A task runs the
handler's whole pipeline as the caller of the request, and `CancelTask` aborts its signal.
`A2aRemoteAgent.connect(url).call(skill, input)` calls another agent and throws `A2aTaskError` or
`A2aCallError` of the framework when it does not complete.

**What it brings.**

- One handler is a route, an MCP tool and an A2A skill, with one DTO and one set of checks.
- A refused input or a failed check rejects the task with the core's error answer, which the
  calling agent reads by name.
- Tasks, their store and the protocol versions stay the SDK's; the package adds only the mapping.

**Why it is shaped this way.** The skills take structured input (a data part, the skill in
`metadata.skill`), since a service's handlers take DTOs; an agent that reads words and picks the
skills itself is a model's job and comes later on `@leyyo/llm`. The SDK is a peer dependency, so
the protocol follows its releases.

**llm-u342** llm-t329, llm-t330, llm-t331, llm-t332, llm-t333, llm-t334, llm-t335, llm-t336,
llm-t337, llm-t338, llm-t339, llm-t340, llm-t341

## Reranking the candidates of a search (2026-12-18)

**Situation.** Velo's help center finds articles with vector search: the hundred nearest
embeddings of the question. The nearest vectors are not always the best answers, so the search
reranks them with a cross-encoder model (Cohere, Voyage or Jina) and shows the best ten, or gives
them to the chat model as its context.

**In NestJS.** `AiService` of `@nestjs/ai` has no reranking. A team calls `rerank()` of the AI SDK
by hand, without the timeouts, retries and usage events `AiService` gives to the other calls.

**What Leyyo offers.** `rerank({ query, documents, topN })` is a call of `@leyyo/llm` like
`embed`: the results come best first with their index, score and text, and `hasRerank` tells
whether a connection can. `@leyyo/llm-cohere`, `@leyyo/llm-voyage` and `@leyyo/llm-jina` rerank
and embed; the provider is the driver and the config (`LLM_VOYAGE_*`), not the code.

**What it brings.**

- One call for three providers; the request is checked before it costs a call.
- The errors, the timeout, the cancel signal, the health check and the metrics (`op="rerank"`,
  the tokens) of every LLM call.
- The drivers load no library: a small JSON API on `fetch` (`LlmHttpBase`), one dependency less
  per provider.

**Why it is shaped this way.** These providers do not chat, so their connections say so
(`hasChat` is `false`) and refuse a chat with a developer error instead of failing at the
provider. The input type of an embedding (query or document) is an option of the connection, so
a service opens one connection per kind and the call stays the same for every driver.

**llm-u357** llm-t343, llm-t344, llm-t345, llm-t346, llm-t347, llm-t348, llm-t349, llm-t350, llm-t351,
llm-t352, llm-t353, llm-t354, llm-t355, llm-t356

## Cohere's Command models as one more chat provider (2026-12-18)

**Situation.** Velo's support team in the EU runs its assistant on Cohere's Command models
(private deployment, data residency) and its search on Cohere's embeddings and reranker, while
other teams chat on OpenAI or Anthropic.

**In NestJS.** `@nestjs/ai` takes any model of the AI SDK's provider packages, so moving an
assistant to another provider is another package and another model in `AiModule`, not other code.
Reranking is not part of it.

**What Leyyo offers.** `@leyyo/llm-cohere` chats like every driver: `chat`, `stream` and `run`
with tools, structured output and thinking, on `/v2/chat` and its server-sent events, and embeds
and reranks on the same connection. Moving the assistant from Anthropic to Cohere is a change of
driver and config, not of code.

**What it brings.**

- One API for chat, tools, streams, embeddings and reranking on Cohere.
- Cohere's differences stay in the driver: no `auto` tool choice, the tool plan as the text of
  the answer, tool results as documents.
- No library: `fetch` and `postStream` of `LlmHttpBase`.

**Why it is shaped this way.** Cohere's SDK would add a dependency for a few JSON endpoints; the
driver keeps to the wire format of its docs, checked by fakes shaped from them, until an account
lets the shared suite run against the real API.

**llm-u362** llm-t358, llm-t359, llm-t360, llm-t361
