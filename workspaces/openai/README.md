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
🟩 azure

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

# @leyyo/llm-openai

The OpenAI driver of `@leyyo/llm`, on `openai`: OpenAI itself, Azure OpenAI
(`.azure(...)`) and every server with the OpenAI chat API through `baseURL` (vLLM, LM Studio,
Groq, DeepSeek, Ollama's `/v1`). Applications import the client from here (`openai`).

```ts
import { OpenAiLlmModel } from '@leyyo/llm-openai';

OpenAiLlmModel.create('chat')
  .llm({ model: 'gpt-5-mini', embeddingModel: 'text-embedding-3-small' })
  .openai({ apiKey })
  .attach();
```

It runs on the Chat Completions API. Structured output is a strict `json_schema` response
format; the limit of the answer is `max_completion_tokens`. `OpenAiCompatibleLlmModel` is the
base of drivers of other providers with this API (`@leyyo/llm-qwen`).
