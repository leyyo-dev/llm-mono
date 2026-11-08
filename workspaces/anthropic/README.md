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

                      ░██   ░██                                  ░██
                      ░██   ░██
 ░██████  ░████████░████████░████████ ░██░████░███████ ░████████ ░██ ░███████
      ░██ ░██    ░██  ░██   ░██    ░██░███   ░██    ░██░██    ░██░██░██    ░██
 ░███████ ░██    ░██  ░██   ░██    ░██░██    ░██    ░██░██    ░██░██░██
░██   ░██ ░██    ░██  ░██   ░██    ░██░██    ░██    ░██░███   ░██░██░██    ░██
 ░█████░██░██    ░██   ░████░██    ░██░██     ░███████ ░██░█████ ░██ ░███████
                                                       ░██
                                                       ░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 anthropic
🟩 claude

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

# @leyyo/llm-anthropic

The Anthropic driver of `@leyyo/llm`, on `@anthropic-ai/sdk` (the Messages API). Applications
import the client from here (`anthropic`).

```ts
import { LLM_ANTHROPIC_CONFIG, LlmAnthropic } from '@leyyo/llm-anthropic';

const main = LlmAnthropic.create().configure(LLM_ANTHROPIC_CONFIG).attach(); // LLM_ANTHROPIC_*
const chat = LlmAnthropic.create('chat')
  .configure({ apiKey, model: 'claude-haiku-5-5', maxTokens: 2048 })
  .native({ maxRetries: 2 }) // the options of the Anthropic client
  .attach();
```

Anthropic makes no embeddings (`hasEmbeddings` is `false`). The API needs a limit of the answer:
`maxTokens` is 4096 when neither the call nor the options give one. Structured output uses
`output_config.format`. A bearer token instead of the API key goes into
`.native({ authToken })`. The client never reads `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`
itself.

## Environment variables

| Key                             | Type                 | Default    | Secret | Aliases              |
| ------------------------------- | -------------------- | ---------- | ------ | -------------------- |
| `LLM_ANTHROPIC_API_KEY`         | text \| undefined    | (optional) | secret |                      |
| `LLM_ANTHROPIC_BASE_URL`        | text \| undefined    | (optional) |        | `ANTHROPIC_BASE_URL` |
| `LLM_ANTHROPIC_MODEL`           | text \| undefined    | (optional) |        |                      |
| `LLM_ANTHROPIC_EMBEDDING_MODEL` | text \| undefined    | (optional) |        |                      |
| `LLM_ANTHROPIC_MAX_TOKENS`      | integer \| undefined | (optional) |        |                      |
| `LLM_ANTHROPIC_TIMEOUT_MS`      | integer \| undefined | (optional) |        |                      |

Read only when an instance is configured with the config of the driver (on demand); an instance named other than `main` reads the same keys with its name after the prefix (`LLM_ANTHROPIC_SUMMARY_API_KEY`). An application that gives options sets none of them. Anthropic makes no embeddings, so `LLM_ANTHROPIC_EMBEDDING_MODEL` is not used.
