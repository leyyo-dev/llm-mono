# leyyo/llm-mono design

Status: written 2026-11-07; the base and seven drivers. The decisions are in section 9; what is
left is in `todo.md`.

## 1. Goal and scope

Named models of large language model providers, set up the same way for every provider and handed
to the application through DI. It follows the shape of leyyo/sql-mono and leyyo/vector-mono and is
a thin layer:

- one setup chain per provider, with the same Leyyo options for all of them,
- named models, opened at bootstrap and closed at shutdown,
- chats (`chat`), streamed chats (`stream`), tools, structured output, a tool loop (`run`) and
  embeddings (`embed`); the driver's own client (`native`) for everything else,
- one set of error classes, one shape of messages, answers and usage, mapped from every driver.

Out of scope, for good or for now:

- **Agent frameworks** (LangChain, LangGraph, Mastra, the Agents SDKs). `run` is the only loop; an
  adapter may come later (`todo.md`).
- **Audio, image generation, files, batches, fine-tuning, realtime.** Through `native`.
- **Prompt templates, memory of conversations, retrieval.** The application's business; vectors
  go to leyyo/vector-mono.
- **Environment variables.** The application passes the options.

## 2. Not providers

LLM providers are remote systems (`prv.6.1`): several of a kind (two OpenAI accounts, a cheap and
a strong model), each owning a client.

| vector-mono     | llm-mono     | Role                                                        |
| --------------- | ------------ | ----------------------------------------------------------- |
| `VectorStore`   | `LlmModel`   | abstract base of a model; drivers extend it                 |
| `VectorSetup`   | `LlmSetup`   | the setup chain, ending with `.attach()`                    |
| `vectors`       | `llms`       | the pool of attached models, by name (`prv.6.4`)            |
| `VectorHost`    | `LlmHost`    | joins the lifecycle: opens at bootstrap, closes at shutdown |
| `@InjectVector` | `@InjectLlm` | lazy accessor over the pool                                 |

A named instance is a client with defaults (`model`, `embeddingModel`, `maxTokens`, `timeoutMs`);
every call may name another model of the same provider.

## 3. Packages

| Folder                 | Package                | Library                                            | Embeddings |
| ---------------------- | ---------------------- | -------------------------------------------------- | ---------- |
| `workspaces/base`      | `@leyyo/llm`           | none; `MemoryLlmModel` in memory                   | yes        |
| `workspaces/openai`    | `@leyyo/llm-openai`    | `openai`: OpenAI, Azure OpenAI, compatible servers | yes        |
| `workspaces/qwen`      | `@leyyo/llm-qwen`      | `openai` through `@leyyo/llm-openai`, DashScope    | yes        |
| `workspaces/anthropic` | `@leyyo/llm-anthropic` | `@anthropic-ai/sdk`                                | no         |
| `workspaces/google`    | `@leyyo/llm-google`    | `@google/genai`: Gemini API and Vertex AI          | yes        |
| `workspaces/mistral`   | `@leyyo/llm-mistral`   | `@mistralai/mistralai`                             | yes        |
| `workspaces/bedrock`   | `@leyyo/llm-bedrock`   | `@aws-sdk/client-bedrock-runtime`, Converse API    | yes        |
| `workspaces/ollama`    | `@leyyo/llm-ollama`    | `ollama`: local and self-hosted models             | yes        |

## 4. The API

```ts
const chat = OpenAiLlmModel.create('chat')
  .llm({ model: 'gpt-5-mini', embeddingModel: 'text-embedding-3-small', timeoutMs: 60_000 })
  .openai({ apiKey })
  .attach();

const answer = await chat.chat({
  system: 'You answer briefly.',
  messages: [{ role: 'user', content: 'What is the capital of France?' }],
});
// { model, message, text, toolCalls, finish, usage, output? }

for await (const chunk of chat.stream({ messages })) {
  // { type: 'text', text } ..., then { type: 'done', response }
}

const result = await chat.run({
  messages,
  tools: [{ name: 'get_weather', description, parameters, execute: (input) => weatherOf(input) }],
});

const { vectors } = await chat.embed({ inputs: ['a text', 'another'] });
```

- **Messages.** `user` (text, base64 images), `assistant` (text, tool calls) and `tool` (tool
  results); the system prompt is `system`. Content is a text or a list of parts; drivers receive
  parts only. The first message is from the user (Anthropic and Gemini require it).
- **Tools** have a name, a description and a JSON Schema of their arguments. `toolChoice` is
  `auto`, `none`, `required` or `{ name }`. Providers that cannot force a tool (Ollama, `none` on
  Bedrock) do their best and say so in the driver's JSDoc.
- **Structured output.** `output: { name, schema }`; the answer is JSON of the schema, parsed into
  `output`. Drivers use the provider's own form (OpenAI and Mistral `json_schema`, Gemini
  `responseJsonSchema`, Ollama `format`, Qwen `json_object` with the schema in the system prompt)
  or a forced tool. An answer that is not JSON is `LlmOutputError`; validating it against the
  schema is the application's (`@leyyo/rule-zod`).
- **Finish.** `stop`, `length`, `tool-calls`, `content-filter`, `other` (`LlmFinish`).
- **Usage.** `inputTokens` and `outputTokens` of every answer, 0 where the provider does not say.
- **The tool loop.** `run` sends the chat, runs every called tool that has `execute`, sends the
  results back, and stops when the model answers without tools, when it calls a tool without code
  (for the application to answer), or with `LlmStepLimitError` after `maxSteps` (10). A tool that
  throws becomes a failed result with its message, and the loop goes on. A forced tool choice is
  forced in the first step only.
- **Embeddings.** `embed({ inputs, dimensions? })` gives one vector per input; drivers split long
  lists into the provider's batch size. `hasEmbeddings` is `false` for Anthropic.
- **Timeout and cancel.** `.llm({ timeoutMs })` aborts a call after that (a stream: after that long
  without a chunk) with `LlmUnavailableError`; the caller's `signal` cancels it with
  `LlmCancelledError`. Both reach the provider's request.

## 5. Errors

| Class                    | Base                      | When                                                     |
| ------------------------ | ------------------------- | -------------------------------------------------------- |
| `LlmUnavailableError`    | `ServiceUnavailableError` | not reachable, overloaded, 5xx, timed out                |
| `LlmAuthenticationError` | `ServiceUnavailableError` | credentials refused or no right to the model             |
| `LlmQuotaError`          | `TooManyRequestsError`    | rate limit, quota                                        |
| `LlmRequestError`        | `BaseError`               | unknown model, prompt too long, a tool or schema refused |
| `LlmOutputError`         | `BadGatewayError`         | structured output that is not JSON                       |
| `LlmStepLimitError`      | `BaseError`               | the tool loop reached `maxSteps`                         |
| `LlmCancelledError`      | `BaseError`               | the caller's signal aborted the call                     |
| `LlmProviderError`       | `BaseError`               | anything else                                            |

Mistakes in the code are `DeveloperError`s with a key: `leyyo.llm.invalid-name`,
`invalid-options`, `invalid-request`, `no-model`, `no-embeddings`, `not-connected`, and the pool's
`not-found`, `wrong-class`, `duplicate-name`, `not-attached`.

## 6. Lifecycle, health and metrics

`connect` creates the client and makes no call, so a provider that is down does not stop the
start. `ping` makes one cheap call that needs the provider and the credentials (listing the
models; Bedrock resolves its credentials, its runtime API has no list), never a chat. With
`@leyyo/app-infra` loaded, `LlmHost` registers a non-critical health check `llm-<name>` and attaches
`llmMetrics`: `llm_operations_total{connection, op, result}`,
`llm_operation_duration_seconds{connection, op}` and `llm_tokens_total{connection, model, kind}`.
Labels never hold a prompt, an answer or a tool argument (`inf.4.3`).

## 7. Memory implementation

`MemoryLlmModel` (`prv.6.8`) answers in the process: the replies pushed to `native.replies` first,
then on its own (JSON of the schema for structured output, a call of a tool the user names or that
is forced, the outputs of the tools after their results, the user's text otherwise). A word is a
token; its embeddings hash the words, so texts that share words are close. It keeps every prompt
in `native.prompts`. The shared suite runs on it.

## 8. Tests

`@leyyo/llm/testing` exports `llmSuite(file, { attach, unknownModel?, gaps? })`: ping, a chat, a
cut answer, a stream, a tool call, the tool loop, structured output, embeddings, an unknown model,
a cancelled call, a closed model. Every driver runs it when its credentials or address are set,
and has offline tests on a fake HTTP server of its API.

## 9. Decisions

- 2026-11-07: model providers, not agent frameworks, are the drivers; the tool loop lives in the
  base and runs on every driver.
- 2026-11-07: embeddings belong here (`embed`); vector-mono stores vectors and never depends on
  llm-mono.
- 2026-11-07: Qwen runs on DashScope's OpenAI-compatible API, as a driver on `@leyyo/llm-openai`
  (`OpenAiCompatibleLlmModel`); Qwen on Ollama or vLLM goes through those drivers.
- 2026-11-07: OpenAI runs on the Chat Completions API, which the compatible servers share; the
  Responses API later (`todo.md`).
- 2026-11-07: `connect` makes no call to the provider; `ping` does.
- 2026-11-07: tool parameters and output schemas are JSON Schema objects; zod schemas through
  `@leyyo/rule-zod` later.
