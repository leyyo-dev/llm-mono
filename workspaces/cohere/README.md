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
🟩 rerank
🟩 embeddings
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-cohere

The Cohere driver of `@leyyo/llm`: embeddings and reranking on Cohere's HTTP API, called with
`fetch` (no library), on `LlmHttpBase` of the base.

```ts
import { LLM_COHERE_CONFIG, LlmCohere } from '@leyyo/llm-cohere';

const search = LlmCohere.create('search').configure(LLM_COHERE_CONFIG).attach(); // LLM_COHERE_SEARCH_*
const ranker = LlmCohere.create('ranker')
  .configure({ apiKey, embeddingModel: 'embed-v4.0', rerankModel: 'rerank-v3.5' })
  .attach();

const { vectors } = await ranker.embed({ inputs: ['a red bike'] });
const { results } = await ranker.rerank({ query: 'bike', documents, topN: 10 });
```

- `embed` and `rerank` work as on every driver (`hasEmbeddings`, `hasRerank`); it does not chat:
  `hasChat` is `false`, and `chat`, `stream` and `run` refuse with `leyyo.llm.no-chat`.
- `inputType` (Cohere's `input_type`: `search_document` (default), `search_query`, `classification`, `clustering`) goes with every embedding of the connection; a service that embeds both
  queries and documents opens two connections.
- It calls API v2 (`/v2/embed`, `/v2/rerank`). Embeddings go in requests of at most 96 texts as
  `float` vectors; `dimensions` is `output_dimension` (embed-v4.0). The chat of the Command models is
  not here yet (`hasChat` is `false`).
- The API key goes as `Authorization: Bearer <key>`. `.native({ baseUrl, headers, fetch })`
  adds headers or replaces `fetch`; the options win over it. The address is `https://api.cohere.com` unless
  `baseUrl` gives another.
- An HTTP error status is mapped like on every driver (401/403 `LlmAuthenticationError`, 429
  `LlmQuotaError` with `retryAfterMs` from `Retry-After`, 400/404/422 `LlmRequestError`, 5xx
  `LlmUnavailableError`), with `LlmHttpStatusError` (`status`, `path`, `providerMessage`) as its
  cause; a refused connection is `LlmUnavailableError`.
- Every call is sent once: `maxRetries` above 0 stops `connect` (`leyyo.llm.no-retries`).
- The health check embeds `ping` on the `embeddingModel`, else reranks it on the `rerankModel`;
  without either it calls nothing.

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
(`LLM_COHERE_INSECURE_REASON`) or the trusted network of the deployment lets it through. `MODEL`,
`MAX_TOKENS` and `STREAM_IDLE_TIMEOUT_MS` are the keys every driver shares; this one does not chat,
so they change nothing.

Read only when an instance is configured with the config of the driver (on demand); an instance
named other than `main` reads the same keys with its name after the prefix
(`LLM_COHERE_SEARCH_API_KEY`). An application that gives options sets none of them.

## Tests

Offline on a fake HTTP server. The real run waits for an account: it runs when
`LLM_COHERE_API_KEY` is set (with `_EMBEDDING_MODEL` and `_RERANK_MODEL`), and is skipped otherwise.
