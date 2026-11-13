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

Images go by URL or inline, PDFs inline (`file_data`). `reasoning` is `reasoning_effort` (no
budget); compatible servers that give their reasoning text (`reasoning_content`, `reasoning`:
DeepSeek, vLLM, Ollama's `/v1`) have it in the answer. OpenAI caches prompts on its own, so
`promptCache` changes nothing; the cached and the reasoning tokens come in the usage.
`maxRetries` is the client's.

### The Responses API

`api: 'responses'` (`LLM_OPENAI_API=responses`) runs the connection on OpenAI's Responses API: the
system prompt is its `instructions`, structured output its `text.format`, the reasoning comes back
as its summary (in the stream too), and PDFs go by URL as well. Only it has the built-in tools,
given to every call of the connection: `webSearch: true` (`web_search`) and `fileSearchStores`
(`file_search` over these vector stores); on the Chat Completions API they stop `connect`. It has
no stop sequences: a call with `stop` is refused.

```ts
const research = LlmOpenai.create('research')
  .configure({ apiKey, model: 'gpt-5', api: 'responses', webSearch: true })
  .attach();
```

## Environment variables

| Key                             | Type                                    | Default    | Secret | Aliases             |
| ------------------------------- | --------------------------------------- | ---------- | ------ | ------------------- |
| `LLM_OPENAI_API_KEY`            | text \| undefined                       | (optional) | secret |                     |
| `LLM_OPENAI_BASE_URL`           | text \| undefined                       | (optional) |        | `OPENAI_BASE_URL`   |
| `LLM_OPENAI_ORGANIZATION`       | text \| undefined                       | (optional) |        | `OPENAI_ORG_ID`     |
| `LLM_OPENAI_PROJECT`            | text \| undefined                       | (optional) |        | `OPENAI_PROJECT_ID` |
| `LLM_OPENAI_MODEL`              | text \| undefined                       | (optional) |        |                     |
| `LLM_OPENAI_EMBEDDING_MODEL`    | text \| undefined                       | (optional) |        |                     |
| `LLM_OPENAI_MAX_TOKENS`         | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_TIMEOUT_MS`         | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_API`                | leyyo.llm.openai.OpenaiApi \| undefined | (optional) |        |                     |
| `LLM_OPENAI_WEB_SEARCH`         | boolean \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_FILE_SEARCH_STORES` | List<text> \| undefined                 | (optional) |        |                     |
| `LLM_OPENAI_MAX_RETRIES`        | integer \| undefined                    | (optional) |        |                     |

Read only when an instance is configured with the config of the driver (on demand); an instance named other than `main` reads the same keys with its name after the prefix (`LLM_OPENAI_SUMMARY_API_KEY`). An application that gives options sets none of them.
