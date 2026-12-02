<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██
░██░██
░██░██░█████████████         ░████████░██    ░██    ░██ ░███████ ░████████
░██░██░██   ░██   ░██░██████░██    ░██░██    ░██    ░██░██    ░██░██    ░██
░██░██░██   ░██   ░██       ░██    ░██ ░██  ░████  ░██ ░█████████░██    ░██
░██░██░██   ░██   ░██       ░██   ░███  ░██░██ ░██░██  ░██       ░██    ░██
░██░██░██   ░██   ░██        ░█████░██   ░███   ░███    ░███████ ░██    ░██
                                   ░██
                                   ░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 qwen
🟩 dashscope
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-qwen

The Qwen driver of `@leyyo/llm`: Alibaba Cloud Model Studio (DashScope) through its
OpenAI-compatible API, on `@leyyo/llm-openai`.

```ts
import { LLM_QWEN_CONFIG, LlmQwen } from '@leyyo/llm-qwen';

const main = LlmQwen.create().configure(LLM_QWEN_CONFIG).attach(); // LLM_QWEN_*
const chat = LlmQwen.create('chat')
  .configure({
    apiKey,
    region: 'international',
    model: 'qwen-plus',
    embeddingModel: 'text-embedding-v4',
  })
  .attach();
```

The region (`international` or `china`, `QwenRegion`) picks the address; a `baseUrl` wins over it.
The limit of the answer is `max_tokens`; structured output is a `json_object` response format
with the schema in the system prompt; an embedding request takes at most 10 texts. Its config is
its own, with no fallback to `LLM_OPENAI_*` (`dsr.5.7`). Qwen models on Ollama or vLLM go through
`@leyyo/llm-ollama` or `@leyyo/llm-openai`.

It runs on the Chat Completions API only: `api: 'responses'` and the built-in tools stop
`connect`. It takes no files. Recordings of wav and mp3 go as `input_audio`, inline as a data URL
or by their address (the Qwen-Omni models). `reasoning` is DashScope's thinking
(`enable_thinking` with a `thinking_budget`: `budgetTokens`, or the budget of the effort); the thinking comes back as
`reasoning_content`, some models think only in a stream.

## Environment variables

| Key                               | Type                    | Default    | Secret | Aliases |
| --------------------------------- | ----------------------- | ---------- | ------ | ------- |
| `LLM_QWEN_API_KEY`                | text \| undefined       | (optional) | secret |         |
| `LLM_QWEN_REGION`                 | QwenRegion \| undefined | (optional) |        |         |
| `LLM_QWEN_BASE_URL`               | text \| undefined       | (optional) |        |         |
| `LLM_QWEN_MODEL`                  | text \| undefined       | (optional) |        |         |
| `LLM_QWEN_EMBEDDING_MODEL`        | text \| undefined       | (optional) |        |         |
| `LLM_QWEN_MAX_TOKENS`             | integer \| undefined    | (optional) |        |         |
| `LLM_QWEN_TIMEOUT_MS`             | integer \| undefined    | (optional) |        |         |
| `LLM_QWEN_STREAM_IDLE_TIMEOUT_MS` | integer \| undefined    | (optional) |        |         |
| `LLM_QWEN_PING_TIMEOUT_MS`        | integer \| undefined    | (optional) |        |         |
| `LLM_QWEN_MAX_RETRIES`            | integer \| undefined    | (optional) |        |         |
| `LLM_QWEN_EAGER`                  | boolean \| undefined    | (optional) |        |         |
| `LLM_QWEN_INSECURE_REASON`        | text \| undefined       | (optional) |        |         |

Since 2026-12-02 (common-1660) an `http://` `baseUrl` off loopback, from the options or from `.native(...)`, is refused when the connection is attached, or at start for a config (`leyyo.core.transport.refused`); before, it went to the library as it was. `insecure: { reason }` (`LLM_QWEN_INSECURE_REASON`) or the trusted network of the deployment (`TRANSPORT_TRUSTED_HOSTS`) lets it through; loopback needs neither.

The timeouts are ceilings that only stop a call from waiting forever: `LLM_QWEN_TIMEOUT_MS` bounds a whole chat or embedding (10 minutes when not set), `LLM_QWEN_STREAM_IDLE_TIMEOUT_MS` the wait for each chunk of a stream (2 minutes), `LLM_QWEN_PING_TIMEOUT_MS` the health check (15 seconds); 0 turns one off. `LLM_QWEN_EAGER=true` opens the connection at start instead of on its first call; `LLM_EAGER` wins over it.

Read only when an instance is configured with the config of the driver (on demand); an instance named other than `main` reads the same keys with its name after the prefix (`LLM_QWEN_SUMMARY_API_KEY`). An application that gives options sets none of them. `QwenRegion` is `international` or `china`.
