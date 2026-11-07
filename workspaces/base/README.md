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
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 chat
🟩 embeddings
🟩 tools

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

# @leyyo/llm

The LLM base of the Leyyo platform: named models of LLM providers, chats with tools,
streaming, structured output, a tool loop and embeddings, one set of errors, a memory model and
the shared driver tests (`@leyyo/llm/testing`). Drivers extend `LlmModel`; the application
attaches them and injects them with `@InjectLlm`.

```ts
import { InjectLlm, MemoryLlmModel, type LlmModel } from '@leyyo/llm';

MemoryLlmModel.create('chat').llm({ model: 'memory' }).memory().attach();

class AnswerService {
  @InjectLlm('chat') accessor chat!: LlmModel;

  async answer(question: string): Promise<string> {
    const response = await this.chat.chat({
      system: 'You answer briefly.',
      messages: [{ role: 'user', content: question }],
    });
    return response.text;
  }
}
```

| Method   | What it does                                                                   |
| -------- | ------------------------------------------------------------------------------ |
| `chat`   | sends a chat, gives `{ text, toolCalls, finish, usage, output? }`              |
| `stream` | the same as text chunks, then one `done` chunk with the whole answer           |
| `run`    | runs the tools with `execute` until the model answers without one (`maxSteps`) |
| `embed`  | one vector per input text                                                      |
| `ping`   | a cheap call to the provider, never a chat (the health check)                  |

`.llm({ model, embeddingModel, maxTokens, timeoutMs })` gives the defaults of every call; a call
may name another model. Structured output (`output: { name, schema }`) is parsed into `output`.
The memory implementation is `MemoryLlmModel`: it gives the replies pushed to
`native.replies`, answers on its own otherwise, and keeps every prompt in `native.prompts`.

## Health and metrics

When the application has imported `@leyyo/app-infra`, `LlmHost` gives every model a
non-critical health check, `llm-<name>` (`ping()`), and `llmMetrics` measures:

| Metric                           | Labels                        |
| -------------------------------- | ----------------------------- |
| `llm_operations_total`           | `connection`, `op`, `result`  |
| `llm_operation_duration_seconds` | `connection`, `op`            |
| `llm_tokens_total`               | `connection`, `model`, `kind` |

`op` is `connect`, `ping`, `chat`, `stream` or `embed` (`run` counts as its chats); `kind` is
`input` or `output`. The labels never hold a prompt, an answer or a tool argument.
