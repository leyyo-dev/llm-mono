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

 ░███████ ░████████  ░███████ ░████████  ░██████  ░██
░██    ░██░██    ░██░██    ░██░██    ░██      ░██ ░██
░██    ░██░██    ░██░█████████░██    ░██ ░███████ ░██
░██    ░██░███   ░██░██       ░██    ░██░██   ░██ ░██
 ░███████ ░██░█████  ░███████ ░██    ░██ ░█████░██░██
          ░██
          ░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 openai

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

# @leyyo/llm-openai

The OpenAI driver of `@leyyo/llm`, on `openai`: OpenAI itself and every server with the OpenAI
chat API through `baseUrl` (vLLM, LM Studio, Groq, DeepSeek, Ollama's `/v1`). Azure OpenAI has its
own driver, `@leyyo/llm-azure-openai`. Applications import the client from here (`openai`).

```ts
import { LLM_OPENAI_CONFIG, LlmOpenai } from '@leyyo/llm-openai';

const main = LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach(); // LLM_OPENAI_*
const local = LlmOpenai.create('local')
  .configure({ baseUrl: 'http://localhost:11434/v1', apiKey: 'none', model: 'qwen2.5:1.5b' })
  .native({ maxRetries: 0 }) // the options of the OpenAI client
  .attach();
```

It runs on the Chat Completions API. Structured output is a strict `json_schema` response
format; the limit of the answer is `max_completion_tokens`. The API key is required by the client;
a server that needs none takes any text. The client never reads an environment variable itself:
what the options and `.native(...)` leave out is `null` for it. `LlmOpenai` is the base of the
drivers of other providers with this API (`@leyyo/llm-qwen`, `@leyyo/llm-azure-openai`), each with
its own config.

## Environment variables

| Key                          | Type                 | Default    | Secret | Aliases             |
| ---------------------------- | -------------------- | ---------- | ------ | ------------------- |
| `LLM_OPENAI_API_KEY`         | text \| undefined    | (optional) | secret |                     |
| `LLM_OPENAI_BASE_URL`        | text \| undefined    | (optional) |        | `OPENAI_BASE_URL`   |
| `LLM_OPENAI_ORGANIZATION`    | text \| undefined    | (optional) |        | `OPENAI_ORG_ID`     |
| `LLM_OPENAI_PROJECT`         | text \| undefined    | (optional) |        | `OPENAI_PROJECT_ID` |
| `LLM_OPENAI_MODEL`           | text \| undefined    | (optional) |        |                     |
| `LLM_OPENAI_EMBEDDING_MODEL` | text \| undefined    | (optional) |        |                     |
| `LLM_OPENAI_MAX_TOKENS`      | integer \| undefined | (optional) |        |                     |
| `LLM_OPENAI_TIMEOUT_MS`      | integer \| undefined | (optional) |        |                     |

Read only when an instance is configured with the config of the driver (on demand); an instance named other than `main` reads the same keys with its name after the prefix (`LLM_OPENAI_SUMMARY_API_KEY`). An application that gives options sets none of them.
