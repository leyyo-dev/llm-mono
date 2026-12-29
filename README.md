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

_Common interfaces and adapters for large language model providers._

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

| Workspace                                                                               | Package                                                                            | What it is                                                                                                                                                                     |
| --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [base](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/base)                 | [`@leyyo/llm`](https://www.npmjs.com/package/@leyyo/llm)                           | The LLM base of the Leyyo platform for Node.js: named models, chats with tools, streaming, structured output and embeddings, a tool loop, one set of errors and a memory model |
| [testing](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/testing)           | [`@leyyo/llm-testing`](https://www.npmjs.com/package/@leyyo/llm-testing)           | the shared driver tests, on Vitest; a dev dependency of tests only                                                                                                             |
| [openai](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/openai)             | [`@leyyo/llm-openai`](https://www.npmjs.com/package/@leyyo/llm-openai)             | The OpenAI driver of the Leyyo LLM base, on openai: OpenAI and OpenAI-compatible servers                                                                                       |
| [azure-openai](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/azure-openai) | [`@leyyo/llm-azure-openai`](https://www.npmjs.com/package/@leyyo/llm-azure-openai) | The Azure OpenAI driver of the Leyyo LLM base: the OpenAI models of an Azure OpenAI resource, on @leyyo/llm-openai                                                             |
| [qwen](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/qwen)                 | [`@leyyo/llm-qwen`](https://www.npmjs.com/package/@leyyo/llm-qwen)                 | The Qwen driver of the Leyyo LLM base: Alibaba Cloud Model Studio (DashScope) through its OpenAI-compatible API, on @leyyo/llm-openai                                          |
| [anthropic](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/anthropic)       | [`@leyyo/llm-anthropic`](https://www.npmjs.com/package/@leyyo/llm-anthropic)       | The Anthropic driver of the Leyyo LLM base, on @anthropic-ai/sdk                                                                                                               |
| [google](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/google)             | [`@leyyo/llm-google`](https://www.npmjs.com/package/@leyyo/llm-google)             | The Google driver of the Leyyo LLM base, on @google/genai: the Gemini API and Vertex AI                                                                                        |
| [mistral](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/mistral)           | [`@leyyo/llm-mistral`](https://www.npmjs.com/package/@leyyo/llm-mistral)           | The Mistral driver of the Leyyo LLM base, on @mistralai/mistralai                                                                                                              |
| [bedrock](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/bedrock)           | [`@leyyo/llm-bedrock`](https://www.npmjs.com/package/@leyyo/llm-bedrock)           | The Amazon Bedrock driver of the Leyyo LLM base, on @aws-sdk/client-bedrock-runtime (the Converse API)                                                                         |
| [ollama](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/ollama)             | [`@leyyo/llm-ollama`](https://www.npmjs.com/package/@leyyo/llm-ollama)             | The Ollama driver of the Leyyo LLM base, on ollama: local and self-hosted models                                                                                               |
| [langchain](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/langchain)       | [`@leyyo/llm-langchain`](https://www.npmjs.com/package/@leyyo/llm-langchain)       | A Leyyo LLM connection as a LangChain chat model and embeddings                                                                                                                |
| [ai-sdk](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/ai-sdk)             | [`@leyyo/llm-ai-sdk`](https://www.npmjs.com/package/@leyyo/llm-ai-sdk)             | A Leyyo LLM connection as a Vercel AI SDK language model, embedding model and provider                                                                                         |
| [cohere](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/cohere)             | [`@leyyo/llm-cohere`](https://www.npmjs.com/package/@leyyo/llm-cohere)             | The Cohere driver of the Leyyo LLM base: the Command chat, embeddings and reranking of the Cohere API (v2)                                                                     |
| [voyage](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/voyage)             | [`@leyyo/llm-voyage`](https://www.npmjs.com/package/@leyyo/llm-voyage)             | The Voyage AI driver of the Leyyo LLM base: embeddings and reranking                                                                                                           |
| [jina](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/jina)                 | [`@leyyo/llm-jina`](https://www.npmjs.com/package/@leyyo/llm-jina)                 | The Jina AI driver of the Leyyo LLM base: embeddings and reranking                                                                                                             |
| [mcp](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/mcp)                   | [`@leyyo/llm-mcp`](https://www.npmjs.com/package/@leyyo/llm-mcp)                   | Handlers of a Leyyo service as tools of an MCP server (Model Context Protocol), on the pipeline and security of @leyyo/core                                                    |
| [a2a](https://github.com/leyyo-dev/llm-mono/tree/main/workspaces/a2a)                   | [`@leyyo/llm-a2a`](https://www.npmjs.com/package/@leyyo/llm-a2a)                   | Handlers of a Leyyo service as the skills of an A2A agent (Agent2Agent protocol), and a client to call other agents                                                            |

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
