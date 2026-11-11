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

The LLM base of the Leyyo platform: named connections to LLM providers, chats with tools,
streaming, structured output, a tool loop and embeddings, one set of errors, a memory model and
the shared driver tests (`@leyyo/llm/testing`). LLM providers are data sources (the leyyo `dsr`
rule): drivers extend `LlmBase`, their setups `LlmSetup`; the application attaches them and
injects them with `@InjectLlm`.

```ts
import { InjectLlm, LlmMemory, type LlmBase } from '@leyyo/llm';
import { LLM_OPENAI_CONFIG, LlmOpenai } from '@leyyo/llm-openai';

LlmOpenai.configure(LLM_OPENAI_CONFIG); // `main`, reads LLM_OPENAI_*
LlmOpenai.named('summary').configure(LLM_OPENAI_CONFIG); // LLM_OPENAI_SUMMARY_*
LlmMemory.named('test').configure({ model: 'memory' }); // options, no environment

class AnswerService {
  @InjectLlm() accessor chat!: LlmBase;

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

## Setup

`{Driver}.create(name?)` gives the setup; `main` is the default name. `.configure(...)` is
required and called once: the driver's options (`{ apiKey, model }`), or its config, read at
bootstrap: the FQN token (`LLM_OPENAI_CONFIG`), the config class or an arrow returning it. A
connection named other than `main` reads `LLM_{DRIVER}_{NAME}_*`. `.native(...)` gives the
library's own options (retries, `fetch`, credential providers); where it sets what the options
set, the options win and a warning is logged. `.attach()` adds the connection to `llms`.

Every driver's options extend `LlmOptions`, the defaults of its calls (`LlmConfig` holds their
keys for every driver's config):

| Option           | Key                            | What it is                                      |
| ---------------- | ------------------------------ | ----------------------------------------------- |
| `model`          | `LLM_{DRIVER}_MODEL`           | the model of a chat that names none             |
| `embeddingModel` | `LLM_{DRIVER}_EMBEDDING_MODEL` | the model of an embedding that names none       |
| `maxTokens`      | `LLM_{DRIVER}_MAX_TOKENS`      | the most tokens of an answer                    |
| `timeoutMs`      | `LLM_{DRIVER}_TIMEOUT_MS`      | how long a call (a stream: each chunk) may take |

A call may name another model. Structured output (`output: { name, schema }`) is parsed into
`output`. The memory implementation is `LlmMemory`: it has no config, so `.configure(...)` takes
only options (with `models` and `dimensions`); it gives the replies pushed to `native.replies`,
answers on its own otherwise, and keeps every prompt in `native.prompts`.

## Hooks

The application attaches hooks that are told when a connection opens and closes (`docs/hooks.md`
of leyyo/common-mono):

```ts
llms.hook({ opened: (e) => registry.add(e), closed: (e) => registry.remove(e) }); // an LlmHook
llms.hook(httpHookTransport(client), { digestKey: { id: 'k1', secret } }); // or a transport
```

- `opened` (channel `llm.opened`), after a connection opened: `area` (`llm`), `tech`, `name`, the
  driver class, how `.configure(...)` was given (and the config's FQN, prefix and key sources), the
  resolved options in `fields`, `omitted`, `hasNative` and `openedAt`. A `@Secret()` field of the
  driver's config (the API keys, the AWS secrets) goes out as an HMAC-SHA256 digest with the
  `digestKey`, never in clear; without a key it is left out and named in `omitted`, as objects
  only code gives are.
- `closed` (channel `llm.closed`), after it closed: `area`, `tech`, `name`, `closedAt` and
  `openMs`.
- Hooks run after the work, never awaited by it; a failing hook is logged and dropped. Nothing is
  built while no hook is attached. Only the application attaches (`attachGuard`). Memory
  connections report too.

A hook is attached at three levels (`docs/hooks.md` of leyyo/common-mono, section 1.1):

| Level             | Call                                                          | Reaches                        |
| ----------------- | ------------------------------------------------------------- | ------------------------------ |
| every data source | `sourceHooks.hook(h, { override? })` of `@leyyo/core`         | every connection of every area |
| the LLM area      | `llms.hook(h, { override? })`                                 | every LLM connection           |
| one connection    | `LlmOpenai.create('summary').configure(...).hook(h).attach()` | that connection only           |

A connection without hooks of its own sends to every default (every data source, then `llms`). A
connection with hooks of its own sends only to them, unless a default was attached with
`override: true`: that one takes its events and its own hooks are skipped. `.hook(...)` of a setup
may be called several times, each call adding a hook.

## Optional connections

Every connection is required: one that cannot open at bootstrap stops the start. A provider the
application can run without says so where it is defined:

```ts
LlmOllama.named('local').configure(LLM_OLLAMA_CONFIG).optional();
```

Most providers are API clients that open without a call, so an optional one usually goes down
later: a call that fails with `LlmUnavailableError` (or `LlmAuthenticationError`) marks it down,
logged once (`connections` of `@leyyo/core`), and a `ping` is tried in the background; its
calls (`chat`, `stream`, `embed`) fail at once with `LlmUnavailableError` until it answers,
logged once too. One that cannot open at bootstrap is handled the same way. Its health check
shows `required: false`, and `usedBy` lists the classes that inject it (`@InjectLlm`).

## Health and metrics

When the application has imported `@leyyo/app-infra`, `LlmHost` gives every connection a
non-critical health check, `llm-<name>` (`ping()`), and `llmMetrics` measures:

| Metric                           | Labels                        |
| -------------------------------- | ----------------------------- |
| `llm_operations_total`           | `connection`, `op`, `result`  |
| `llm_operation_duration_seconds` | `connection`, `op`            |
| `llm_tokens_total`               | `connection`, `model`, `kind` |

`op` is `connect`, `ping`, `chat`, `stream` or `embed` (`run` counts as its chats); `kind` is
`input` or `output`. The labels never hold a prompt, an answer or a tool argument.

## Testing

`@leyyo/llm/testing` exports `llmSuite(file, { attach, unknownModel?, gaps? })`, the shared suite
every driver runs, and `llmEnvOf(prefix)`, the keys of a driver's tests from its own environment
variables (`llmEnvOf('LLM_OPENAI')` gives `{ apiKey, model, ... }` of `LLM_OPENAI_API_KEY`,
`LLM_OPENAI_MODEL`, ...). A driver's suite runs only when its keys are set.
