<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██
░██░██
░██░██░█████████████        ░█████████████  ░███████ ░████████  ░███████
░██░██░██   ░██   ░██░██████░██   ░██   ░██░██    ░██░██    ░██░██    ░██
░██░██░██   ░██   ░██       ░██   ░██   ░██░██    ░██░██    ░██░██    ░██
░██░██░██   ░██   ░██       ░██   ░██   ░██░██    ░██░██    ░██░██    ░██
░██░██░██   ░██   ░██       ░██   ░██   ░██ ░███████ ░██    ░██ ░███████
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 monorepo

🟦 typescript

🟥 x-monorepo

# @leyyo/llm-mono

Large language models of the Leyyo platform for Node.js: the LLM base and its drivers, data sources
of the leyyo `dsr` rule. A model is named, set up the same way for every provider (`.configure(...)`
with options or the driver's `LLM_{DRIVER}_*` config), opens on its first call (at start when it is
eager: `eager`, `LLM_{DRIVER}_EAGER` or `LLM_EAGER`; the memory model of the tests is by default) and closes at shutdown, and is
injected into services. A driver loads its library only when a connection opens and re-exports it
only from its `/sdk` subpath (`import { openai } from '@leyyo/llm-openai/sdk'`). It chats, streams, calls tools, gives structured output, runs a tool
loop and makes embeddings; everything else goes through the library's own client (`native`).
Errors of every library come out as the same error classes, answers in the same shape. Each
workspace versions on its own.

| Workspace    | Folder                    | Package                   | What it is                                                                                                                                                                                              |
| ------------ | ------------------------- | ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| base         | `workspaces/base`         | `@leyyo/llm`              | The LLM base of the Leyyo platform for Node.js: named models, chats with tools, streaming, structured output and embeddings, a tool loop, one set of errors, a memory model and the shared driver tests |
| openai       | `workspaces/openai`       | `@leyyo/llm-openai`       | The OpenAI driver of the Leyyo LLM base, on openai: OpenAI and OpenAI-compatible servers                                                                                                                |
| azure-openai | `workspaces/azure-openai` | `@leyyo/llm-azure-openai` | The Azure OpenAI driver of the Leyyo LLM base: the OpenAI models of an Azure OpenAI resource, on @leyyo/llm-openai                                                                                      |
| qwen         | `workspaces/qwen`         | `@leyyo/llm-qwen`         | The Qwen driver of the Leyyo LLM base: Alibaba Cloud Model Studio (DashScope) through its OpenAI-compatible API, on @leyyo/llm-openai                                                                   |
| anthropic    | `workspaces/anthropic`    | `@leyyo/llm-anthropic`    | The Anthropic driver of the Leyyo LLM base, on @anthropic-ai/sdk                                                                                                                                        |
| google       | `workspaces/google`       | `@leyyo/llm-google`       | The Google driver of the Leyyo LLM base, on @google/genai: the Gemini API and Vertex AI                                                                                                                 |
| mistral      | `workspaces/mistral`      | `@leyyo/llm-mistral`      | The Mistral driver of the Leyyo LLM base, on @mistralai/mistralai                                                                                                                                       |
| bedrock      | `workspaces/bedrock`      | `@leyyo/llm-bedrock`      | The Amazon Bedrock driver of the Leyyo LLM base, on @aws-sdk/client-bedrock-runtime (the Converse API)                                                                                                  |
| ollama       | `workspaces/ollama`       | `@leyyo/llm-ollama`       | The Ollama driver of the Leyyo LLM base, on ollama: local and self-hosted models                                                                                                                        |
| langchain    | `workspaces/langchain`    | `@leyyo/llm-langchain`    | A Leyyo LLM connection as a LangChain chat model and embeddings                                                                                                                                         |
| ai-sdk       | `workspaces/ai-sdk`       | `@leyyo/llm-ai-sdk`       | A Leyyo LLM connection as a Vercel AI SDK language model, embedding model and provider                                                                                                                  |

The packages planned are in `workspaces.md`, the design in `docs/design.md`.

## Commands

| Command                    | What it does                                                                |
| -------------------------- | --------------------------------------------------------------------------- |
| `npm run check`            | typecheck, lint, format check, knip and the tests                           |
| `npm run build`            | builds every workspace into its `dist/`                                     |
| `npm test`                 | runs the tests; a provider's suite runs only when its key or address is set |
| `npm run test:dist`        | runs the tests against the built `dist/` output                             |
| `npm run fix`              | formats and fixes lint problems                                             |
| `leyyo commit "<message>"` | commits everything, raising the version of every workspace when needed      |
| `leyyo publish`            | pushes, tests, builds and publishes every workspace the registry lacks      |
