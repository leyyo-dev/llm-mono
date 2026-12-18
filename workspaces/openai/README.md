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
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-openai

The OpenAI driver of `@leyyo/llm`, on `openai`: OpenAI itself and every server with the OpenAI
chat API through `baseUrl` (vLLM, LM Studio, Groq, DeepSeek, Ollama's `/v1`). Azure OpenAI has its
own driver, `@leyyo/llm-azure-openai`.

```ts
import { LLM_OPENAI_CONFIG, LlmOpenai } from '@leyyo/llm-openai';

const main = LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach(); // LLM_OPENAI_*
const local = LlmOpenai.create('local')
  .configure({ baseUrl: 'http://localhost:11434/v1', apiKey: 'none', model: 'qwen2.5:1.5b' })
  .native({ maxRetries: 0 }) // the options of the OpenAI client
  .attach();
const fast = LlmOpenai.create('fast')
  .configure({ preset: 'groq', apiKey: groqKey, model: 'llama-3.3-70b-versatile' })
  .attach();
```

`preset` (`LLM_OPENAI_PRESET`) names a compatible provider and gives the address of its API
(`OPENAI_PRESET_URLS`): `deepseek`, `groq`, `openrouter`, `together`, `xai` (llm-t312, llm-t313).
`baseUrl`, or `baseURL` of `.native(...)`, wins over it; the model stays the application's, since
the providers rename theirs too often for a default. An unknown preset stops the config load.

The driver loads `openai` when a connection opens (its first call, or at start when it is eager), so
importing `@leyyo/llm-openai` loads no library. An application that needs the library itself imports
it from the `/sdk` subpath, never from the main entry (llm-t279); an import of `openai` from
`@leyyo/llm-openai` must change to:

```ts
import { openai } from '@leyyo/llm-openai/sdk';
```

It runs on the Chat Completions API. Structured output is a `json_schema` response format, strict
when the schema allows it (every property required, `additionalProperties: false`; a zod
`.optional()` field makes it non-strict, `.nullable()` keeps it strict); a refusal is the text of
the answer with `finish: 'content-filter'`; the limit of the answer is `max_completion_tokens`. The
API key is required by the client; a server that needs none takes any text. The client never reads
an environment variable itself: what the options and `.native(...)` leave out is `null` for it
(llm-t245). `LlmOpenai` is the base of the drivers of other providers with this API
(`@leyyo/llm-qwen`, `@leyyo/llm-azure-openai`), each with its own config. A driver that extends it
builds its client in `clientOf(options, sdk)`: `sdk` is the module of `openai`, loaded when the
connection opens, so a subclass makes its client from it (`new sdk.AzureOpenAI(...)`) and imports
`openai` only as a type (`import type { openai } from '@leyyo/llm-openai/sdk'`). An override of the
former `clientOf(options)` must take the second parameter.

Images go by URL or inline, PDFs inline (`file_data`), recordings of wav and mp3 inline
(`input_audio`, for the audio models such as `gpt-4o-audio-preview`). `reasoning` is `reasoning_effort` (no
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
no stop sequences: a call with `stop` is refused. It takes no recordings (its messages have no
audio input).

```ts
const research = LlmOpenai.create('research')
  .configure({ apiKey, model: 'gpt-5', api: 'responses', webSearch: true })
  .attach();
```

### Computer use

`computerUse: { displayWidth, displayHeight, environment }` (options only; the Responses API
only, with `computer-use-preview`) gives the model OpenAI's computer use tool
(`computer_use_preview`). The application drives the computer: a
`computer_call` of the answer is a tool call named `openaiComputer.toolName` (`computer`), read
with `openaiComputer.callOf(call)` as an `OpenaiComputerCall` (its `actions`: `click`,
`double-click`, `drag`, `keypress`, `move`, `screenshot`, `scroll`, `type`, `wait`; the
`safetyChecks` waiting). After the actions it sends `openaiComputer.resultOf(call, screenshot,
acknowledged)` in a tool message, which goes to OpenAI as the `computer_call_output` with the
screenshot (inline or by URL) and the safety checks it acknowledges. `run` stops at a computer
call, since no handler has its name. A function tool named `computer` is refused next to it.

```ts
const browser = LlmOpenai.create('browser')
  .configure({
    apiKey,
    model: 'computer-use-preview',
    api: 'responses',
    computerUse: { displayWidth: 1280, displayHeight: 800, environment: 'browser' },
  })
  .attach();

let messages: LlmMessage[] = [{ role: 'user', content: 'Find the release notes' }];
for (;;) {
  const answer = await browser.chat({ messages });
  const call = answer.toolCalls[0];
  const computer = call === undefined ? undefined : openaiComputer.callOf(call);
  if (call === undefined || computer === undefined) break;
  const screenshot = await performAll(computer.actions); // the application's own code
  messages = [
    ...messages,
    answer.message,
    { role: 'tool', content: [openaiComputer.resultOf(call, screenshot)] },
  ];
}
```

## Environment variables

| Key                                 | Type                                    | Default    | Secret | Aliases             |
| ----------------------------------- | --------------------------------------- | ---------- | ------ | ------------------- |
| `LLM_OPENAI_API_KEY`                | text \| undefined                       | (optional) | secret |                     |
| `LLM_OPENAI_BASE_URL`               | text \| undefined                       | (optional) |        | `OPENAI_BASE_URL`   |
| `LLM_OPENAI_ORGANIZATION`           | text \| undefined                       | (optional) |        | `OPENAI_ORG_ID`     |
| `LLM_OPENAI_PROJECT`                | text \| undefined                       | (optional) |        | `OPENAI_PROJECT_ID` |
| `LLM_OPENAI_MODEL`                  | text \| undefined                       | (optional) |        |                     |
| `LLM_OPENAI_EMBEDDING_MODEL`        | text \| undefined                       | (optional) |        |                     |
| `LLM_OPENAI_MAX_TOKENS`             | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_TIMEOUT_MS`             | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_STREAM_IDLE_TIMEOUT_MS` | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_PING_TIMEOUT_MS`        | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_API`                    | leyyo.llm.openai.OpenaiApi \| undefined | (optional) |        |                     |
| `LLM_OPENAI_WEB_SEARCH`             | boolean \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_FILE_SEARCH_STORES`     | List<text> \| undefined                 | (optional) |        |                     |
| `LLM_OPENAI_MAX_RETRIES`            | integer \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_EAGER`                  | boolean \| undefined                    | (optional) |        |                     |
| `LLM_OPENAI_INSECURE_REASON`        | text \| undefined                       | (optional) |        |                     |

Since 2026-12-02 (common-1660) an `http://` `baseUrl` off loopback, from the options or from `.native(...)`, is refused when the connection is attached, or at start for a config (`leyyo.core.transport.refused`); before, it went to the library as it was. `insecure: { reason }` (`LLM_OPENAI_INSECURE_REASON`) or the trusted network of the deployment (`TRANSPORT_TRUSTED_HOSTS`) lets it through; loopback needs neither.

The timeouts are ceilings that only stop a call from waiting forever: `LLM_OPENAI_TIMEOUT_MS` bounds a whole chat or embedding (10 minutes when not set), `LLM_OPENAI_STREAM_IDLE_TIMEOUT_MS` the wait for each chunk of a stream (2 minutes), `LLM_OPENAI_PING_TIMEOUT_MS` the health check (15 seconds); 0 turns one off. `LLM_OPENAI_EAGER=true` opens the connection at start instead of on its first call; `LLM_EAGER` wins over it.

Read only when an instance is configured with the config of the driver (on demand); an instance named other than `main` reads the same keys with its name after the prefix (`LLM_OPENAI_SUMMARY_API_KEY`). An application that gives options sets none of them.
