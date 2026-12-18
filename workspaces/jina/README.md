<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██                      ░██░██
░██░██
░██░██░█████████████        ░██░██░████████  ░██████
░██░██░██   ░██   ░██░██████░██░██░██    ░██      ░██
░██░██░██   ░██   ░██       ░██░██░██    ░██ ░███████
░██░██░██   ░██   ░██       ░██░██░██    ░██░██   ░██
░██░██░██   ░██   ░██       ░██░██░██    ░██ ░█████░██
                            ░██
                          ░███
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 jina
🟩 rerank
🟩 embeddings
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-jina

The Jina AI driver of `@leyyo/llm`: embeddings and reranking on Jina AI's HTTP API, called with
`fetch` (no library), on `LlmHttpBase` of the base.

```ts
import { LLM_JINA_CONFIG, LlmJina } from '@leyyo/llm-jina';

const search = LlmJina.create('search').configure(LLM_JINA_CONFIG).attach(); // LLM_JINA_SEARCH_*
const ranker = LlmJina.create('ranker')
  .configure({
    apiKey,
    embeddingModel: 'jina-embeddings-v3',
    rerankModel: 'jina-reranker-v2-base-multilingual',
  })
  .attach();

const { vectors } = await ranker.embed({ inputs: ['a red bike'] });
const { results } = await ranker.rerank({ query: 'bike', documents, topN: 10 });
```

- `embed` and `rerank` work as on every driver (`hasEmbeddings`, `hasRerank`); it does not chat:
  `hasChat` is `false`, and `chat`, `stream` and `run` refuse with `leyyo.llm.no-chat`.
- `task` (Jina's `task`: `retrieval.query`, `retrieval.passage`, `text-matching`, ...) goes with every embedding of the connection; a service that embeds both
  queries and documents opens two connections.
- Embeddings go in requests of at most 2048 texts; `dimensions` is `dimensions` (the Matryoshka
  models). A reranking asks no documents back (`return_documents: false`); the base adds them.
- The API key goes as `Authorization: Bearer <key>`. `.native({ baseUrl, headers, fetch })`
  adds headers or replaces `fetch`; the options win over it. The address is `https://api.jina.ai/v1` unless
  `baseUrl` gives another.
- An HTTP error status is mapped like on every driver (401/403 `LlmAuthenticationError`, 429
  `LlmQuotaError` with `retryAfterMs` from `Retry-After`, 400/404/422 `LlmRequestError`, 5xx
  `LlmUnavailableError`), with `LlmHttpStatusError` (`status`, `path`, `providerMessage`) as its
  cause; a refused connection is `LlmUnavailableError`.
- Every call is sent once: `maxRetries` above 0 stops `connect` (`leyyo.llm.no-retries`).
- The health check embeds `ping` on the `embeddingModel`, else reranks it on the `rerankModel`;
  without either it calls nothing.

## Environment variables

| Key                               | Type                 | Default    | Secret |
| --------------------------------- | -------------------- | ---------- | ------ |
| `LLM_JINA_API_KEY`                | text \| undefined    | (optional) | secret |
| `LLM_JINA_BASE_URL`               | text \| undefined    | (optional) |        |
| `LLM_JINA_MODEL`                  | text \| undefined    | (optional) |        |
| `LLM_JINA_EMBEDDING_MODEL`        | text \| undefined    | (optional) |        |
| `LLM_JINA_RERANK_MODEL`           | text \| undefined    | (optional) |        |
| `LLM_JINA_TASK`                   | text \| undefined    | (optional) |        |
| `LLM_JINA_MAX_TOKENS`             | integer \| undefined | (optional) |        |
| `LLM_JINA_TIMEOUT_MS`             | integer \| undefined | (optional) |        |
| `LLM_JINA_STREAM_IDLE_TIMEOUT_MS` | integer \| undefined | (optional) |        |
| `LLM_JINA_PING_TIMEOUT_MS`        | integer \| undefined | (optional) |        |
| `LLM_JINA_MAX_RETRIES`            | integer \| undefined | (optional) |        |
| `LLM_JINA_EAGER`                  | boolean \| undefined | (optional) |        |
| `LLM_JINA_INSECURE_REASON`        | text \| undefined    | (optional) |        |

An `http://` `baseUrl` off loopback is refused when the connection is attached, or at start for a
config (`leyyo.core.transport.refused`, common-1660), unless `insecure: { reason }`
(`LLM_JINA_INSECURE_REASON`) or the trusted network of the deployment lets it through. `MODEL`,
`MAX_TOKENS` and `STREAM_IDLE_TIMEOUT_MS` are the keys every driver shares; this one does not chat,
so they change nothing.

Read only when an instance is configured with the config of the driver (on demand); an instance
named other than `main` reads the same keys with its name after the prefix
(`LLM_JINA_SEARCH_API_KEY`). An application that gives options sets none of them.

## Tests

Offline on a fake HTTP server. The real run waits for an account: it runs when
`LLM_JINA_API_KEY` is set (with `_EMBEDDING_MODEL` and `_RERANK_MODEL`), and is skipped otherwise.
