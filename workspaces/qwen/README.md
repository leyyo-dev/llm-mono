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

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

# @leyyo/llm-qwen

The Qwen driver of `@leyyo/llm`: Alibaba Cloud Model Studio (DashScope) through its
OpenAI-compatible API, on `@leyyo/llm-openai`.

```ts
import { QwenLlmModel } from '@leyyo/llm-qwen';

QwenLlmModel.create('chat')
  .llm({ model: 'qwen-plus', embeddingModel: 'text-embedding-v4' })
  .qwen({ apiKey, region: 'international' })
  .attach();
```

The limit of the answer is `max_tokens`; structured output is a `json_object` response format
with the schema in the system prompt; an embedding request takes at most 10 texts. Qwen models on
Ollama or vLLM go through `@leyyo/llm-ollama` or `@leyyo/llm-openai`.
