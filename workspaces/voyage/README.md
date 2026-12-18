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

░██    ░██ ░███████ ░██    ░██ ░██████  ░████████ ░███████
░██    ░██░██    ░██░██    ░██      ░██░██    ░██░██    ░██
 ░██  ░██ ░██    ░██░██    ░██ ░███████░██    ░██░█████████
  ░██░██  ░██    ░██░██   ░███░██   ░██░██   ░███░██
   ░███    ░███████  ░█████░██ ░█████░██░█████░██ ░███████
                           ░██                ░██
                     ░███████           ░███████
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 voyage
🟩 voyageai
🟩 rerank
🟩 embeddings
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-voyage

The Voyage AI driver of `@leyyo/llm`: embeddings and reranking on Voyage AI's HTTP API, called with
`fetch` (no library), on `LlmHttpBase` of the base.

```ts
import { LLM_VOYAGE_CONFIG, LlmVoyage } from '@leyyo/llm-voyage';

const search = LlmVoyage.create('search').configure(LLM_VOYAGE_CONFIG).attach(); // LLM_VOYAGE_SEARCH_*
const ranker = LlmVoyage.create('ranker')
  .configure({ apiKey, embeddingModel: 'voyage-3.5', rerankModel: 'rerank-2.5' })
  .attach();

const { vectors } = await ranker.embed({ inputs: ['a red bike'] });
const { results } = await ranker.rerank({ query: 'bike', documents, topN: 10 });
```

- `embed` and `rerank` work as on every driver (`hasEmbeddings`, `hasRerank`); it does not chat:
  `hasChat` is `false`, and `chat`, `stream` and `run` refuse with `leyyo.llm.no-chat`.
- `inputType` (`query` or `document`, Voyage's `input_type`) goes with every embedding of the connection; a service that embeds both
  queries and documents opens two connections.
- Embeddings go in requests of at most 1000 texts; `dimensions` is `output_dimension` (voyage-3.5,
  voyage-code-3). `topN` of a reranking is `top_k`.
- The API key goes as `Authorization: Bearer <key>`. `.native({ baseUrl, headers, fetch })`
  adds headers or replaces `fetch`; the options win over it. The address is `https://api.voyageai.com/v1` unless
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
| `LLM_VOYAGE_API_KEY`                | text \| undefined    | (optional) | secret |
| `LLM_VOYAGE_BASE_URL`               | text \| undefined    | (optional) |        |
| `LLM_VOYAGE_MODEL`                  | text \| undefined    | (optional) |        |
| `LLM_VOYAGE_EMBEDDING_MODEL`        | text \| undefined    | (optional) |        |
| `LLM_VOYAGE_RERANK_MODEL`           | text \| undefined    | (optional) |        |
| `LLM_VOYAGE_INPUT_TYPE`             | text \| undefined    | (optional) |        |
| `LLM_VOYAGE_MAX_TOKENS`             | integer \| undefined | (optional) |        |
| `LLM_VOYAGE_TIMEOUT_MS`             | integer \| undefined | (optional) |        |
| `LLM_VOYAGE_STREAM_IDLE_TIMEOUT_MS` | integer \| undefined | (optional) |        |
| `LLM_VOYAGE_PING_TIMEOUT_MS`        | integer \| undefined | (optional) |        |
| `LLM_VOYAGE_MAX_RETRIES`            | integer \| undefined | (optional) |        |
| `LLM_VOYAGE_EAGER`                  | boolean \| undefined | (optional) |        |
| `LLM_VOYAGE_INSECURE_REASON`        | text \| undefined    | (optional) |        |

An `http://` `baseUrl` off loopback is refused when the connection is attached, or at start for a
config (`leyyo.core.transport.refused`, common-1660), unless `insecure: { reason }`
(`LLM_VOYAGE_INSECURE_REASON`) or the trusted network of the deployment lets it through. `MODEL`,
`MAX_TOKENS` and `STREAM_IDLE_TIMEOUT_MS` are the keys every driver shares; this one does not chat,
so they change nothing.

Read only when an instance is configured with the config of the driver (on demand); an instance
named other than `main` reads the same keys with its name after the prefix
(`LLM_VOYAGE_SEARCH_API_KEY`). An application that gives options sets none of them.

## Tests

Offline on a fake HTTP server. The real run waits for an account: it runs when
`LLM_VOYAGE_API_KEY` is set (with `_EMBEDDING_MODEL` and `_RERANK_MODEL`), and is skipped otherwise.
