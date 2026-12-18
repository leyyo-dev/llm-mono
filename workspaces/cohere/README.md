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

                    ░██
                    ░██
 ░███████  ░███████ ░████████  ░███████ ░██░████░███████
░██    ░██░██    ░██░██    ░██░██    ░██░███   ░██    ░██
░██       ░██    ░██░██    ░██░█████████░██    ░█████████
░██    ░██░██    ░██░██    ░██░██       ░██    ░██
 ░███████  ░███████ ░██    ░██ ░███████ ░██     ░███████
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 cohere
🟩 chat
🟩 rerank
🟩 embeddings
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-cohere

The Cohere driver of `@leyyo/llm`: the Command models, embeddings and reranking on Cohere's HTTP
API v2, called with `fetch` (no library), on `LlmHttpBase` of the base.

```ts
import { LLM_COHERE_CONFIG, LlmCohere } from '@leyyo/llm-cohere';

const main = LlmCohere.create().configure(LLM_COHERE_CONFIG).attach(); // LLM_COHERE_*
const cohere = LlmCohere.create('cohere')
  .configure({
    apiKey,
    model: 'command-a-03-2025',
    embeddingModel: 'embed-v4.0',
    rerankModel: 'rerank-v3.5',
  })
  .attach();

const { text } = await cohere.chat({ messages: [{ role: 'user', content: 'Hi' }] });
const { vectors } = await cohere.embed({ inputs: ['a red bike'] });
const { results } = await cohere.rerank({ query: 'bike', documents, topN: 10 });
```

- `chat`, `stream` and `run` call `/v2/chat`; a stream reads its server-sent events
  (`content-delta`, `tool-plan-delta`, `tool-call-start`, `tool-call-delta`, `message-end`) and
  fails with `LlmProviderError` `reason: 'truncated'` when `message-end` never comes. The answer
  does not name its model, so the request's is given.
- Tools are `function` tools. Cohere has no `auto` (it is the default) and no choice by name:
  `required` is `tool_choice: 'REQUIRED'`, `none` is `NONE`, and `{ name }` sends only that tool
  with `REQUIRED`. The text the model writes before its calls (`tool_plan`) is the text of the
  answer, and goes back as the plan of an assistant message with tool calls. A tool result goes
  as a `document`.
- Structured output is a `json_object` response format with the schema. `reasoning` is `thinking`
  with a `token_budget` (`budgetTokens`, or the budget of the effort; the reasoning models); the
  thinking comes back as reasoning. Images go inline as data URLs or by their address (the vision
  models); no files, no audio, no prompt cache.
- `maxTokens` is `max_tokens`, `topP` is `p`, `stop` is `stop_sequences`.
- `inputType` (Cohere's `input_type`: `search_document` (default), `search_query`, `classification`, `clustering`) goes with every embedding of the connection; a service that embeds both
  queries and documents opens two connections.
- Embeddings (`/v2/embed`) go in requests of at most 96 texts as `float` vectors; `dimensions` is
  `output_dimension` (embed-v4.0). Reranking is `/v2/rerank`.
- The API key goes as `Authorization: Bearer <key>`. `.native({ baseUrl, headers, fetch })`
  adds headers or replaces `fetch`; the options win over it. The address is `https://api.cohere.com` unless
  `baseUrl` gives another.
- An HTTP error status is mapped like on every driver (401/403 `LlmAuthenticationError`, 429
  `LlmQuotaError` with `retryAfterMs` from `Retry-After`, 400/404/422 `LlmRequestError`, 5xx
  `LlmUnavailableError`), with `LlmHttpStatusError` (`status`, `path`, `providerMessage`) as its
  cause; a refused connection is `LlmUnavailableError`.
- Every call is sent once: `maxRetries` above 0 stops `connect` (`leyyo.llm.no-retries`).
- The health check embeds `ping` on the `embeddingModel`, else reranks it on the `rerankModel`;
  without either it calls nothing (a chat would cost tokens).

## Environment variables

| Key                                 | Type                 | Default    | Secret |
| ----------------------------------- | -------------------- | ---------- | ------ |
| `LLM_COHERE_API_KEY`                | text \| undefined    | (optional) | secret |
| `LLM_COHERE_BASE_URL`               | text \| undefined    | (optional) |        |
| `LLM_COHERE_MODEL`                  | text \| undefined    | (optional) |        |
| `LLM_COHERE_EMBEDDING_MODEL`        | text \| undefined    | (optional) |        |
| `LLM_COHERE_RERANK_MODEL`           | text \| undefined    | (optional) |        |
| `LLM_COHERE_INPUT_TYPE`             | text \| undefined    | (optional) |        |
| `LLM_COHERE_MAX_TOKENS`             | integer \| undefined | (optional) |        |
| `LLM_COHERE_TIMEOUT_MS`             | integer \| undefined | (optional) |        |
| `LLM_COHERE_STREAM_IDLE_TIMEOUT_MS` | integer \| undefined | (optional) |        |
| `LLM_COHERE_PING_TIMEOUT_MS`        | integer \| undefined | (optional) |        |
| `LLM_COHERE_MAX_RETRIES`            | integer \| undefined | (optional) |        |
| `LLM_COHERE_EAGER`                  | boolean \| undefined | (optional) |        |
| `LLM_COHERE_INSECURE_REASON`        | text \| undefined    | (optional) |        |

An `http://` `baseUrl` off loopback is refused when the connection is attached, or at start for a
config (`leyyo.core.transport.refused`, common-1660), unless `insecure: { reason }`
(`LLM_COHERE_INSECURE_REASON`) or the trusted network of the deployment lets it through.

Read only when an instance is configured with the config of the driver (on demand); an instance
named other than `main` reads the same keys with its name after the prefix
(`LLM_COHERE_SEARCH_API_KEY`). An application that gives options sets none of them.

## Tests

Offline on a fake HTTP server, its answers and events shaped as Cohere's docs show them. The real
runs wait for an account: the embedding and reranking run and the shared suite of
`@leyyo/llm-testing` run when `LLM_COHERE_API_KEY` is set (with `_MODEL`, `_EMBEDDING_MODEL` and
`_RERANK_MODEL`), and are skipped otherwise.
