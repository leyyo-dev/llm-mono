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

               ░██            ░██                    ░██
                              ░██                    ░██
░█████████████ ░██ ░███████░████████░██░████░██████  ░██
░██   ░██   ░██░██░██         ░██   ░███         ░██ ░██
░██   ░██   ░██░██ ░███████   ░██   ░██     ░███████ ░██
░██   ░██   ░██░██       ░██  ░██   ░██    ░██   ░██ ░██
░██   ░██   ░██░██ ░███████    ░████░██     ░█████░██░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 mistral

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

# @leyyo/llm-mistral

The Mistral driver of `@leyyo/llm`, on `@mistralai/mistralai` (the Chat Completion API).
Applications import the client from here (`mistral`).

```ts
import { LLM_MISTRAL_CONFIG, LlmMistral } from '@leyyo/llm-mistral';

const main = LlmMistral.create().configure(LLM_MISTRAL_CONFIG).attach(); // LLM_MISTRAL_*
const chat = LlmMistral.create('chat')
  .configure({ apiKey, model: 'mistral-small-latest', embeddingModel: 'mistral-embed' })
  .native({ retryConfig: { strategy: 'none' } }) // the options of the Mistral client
  .attach();
```

`required` tool choice is sent as `any`; structured output is a `json_schema` response format;
tool call arguments may arrive as JSON text or as an object. Without an API key the client gets
an empty one, never `MISTRAL_API_KEY`.

## Environment variables

| Key                           | Type                 | Default    | Secret | Aliases |
| ----------------------------- | -------------------- | ---------- | ------ | ------- |
| `LLM_MISTRAL_API_KEY`         | text \| undefined    | (optional) | secret |         |
| `LLM_MISTRAL_BASE_URL`        | text \| undefined    | (optional) |        |         |
| `LLM_MISTRAL_MODEL`           | text \| undefined    | (optional) |        |         |
| `LLM_MISTRAL_EMBEDDING_MODEL` | text \| undefined    | (optional) |        |         |
| `LLM_MISTRAL_MAX_TOKENS`      | integer \| undefined | (optional) |        |         |
| `LLM_MISTRAL_TIMEOUT_MS`      | integer \| undefined | (optional) |        |         |

Read only when an instance is configured with the config of the driver (on demand); an instance named other than `main` reads the same keys with its name after the prefix (`LLM_MISTRAL_SUMMARY_API_KEY`). An application that gives options sets none of them.
