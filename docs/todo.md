# Later phases

- **Suites against the real providers**: not run yet for OpenAI, Qwen, Anthropic, Google, Mistral
  and Bedrock, nor for the new Azure OpenAI driver (no keys on the developer machine). Run them
  with the `LLM_{DRIVER}_*` keys of `CONTRIBUTING.md` and fix what the providers answer differently.
- **Zod schemas**: tools and structured output take a zod schema of `@leyyo/rule-zod` next to JSON
  Schema, turned into JSON Schema for the provider, and the tool input and the output validated
  with `validator.parse` (`zod.2.1`).
- **Images by URL, files and PDFs** as message parts; audio later.
- **Reasoning**: `reasoning` / thinking options (effort, budget) and the reasoning text and tokens
  in the answer.
- **Prompt caching**: cache markers for Anthropic and Bedrock, cached tokens in the usage.
- **OpenAI Responses API** next to Chat Completions, for the tools only it has (web search, file
  search, computer use).
- **Agent framework adapters**: `@leyyo/llm-langchain` (an `LlmBase` as a LangChain chat model)
  and `@leyyo/llm-ai-sdk` (as a Vercel AI SDK language model), like `vector-langchain`.
- **More drivers**: DeepSeek, Groq, xAI and Together run through `@leyyo/llm-openai` with a
  `baseUrl` today; own packages if their differences grow. Cohere, Vertex AI's Anthropic models.
- **Retries**: the SDKs retry on their own (`maxRetries`); a Leyyo retry policy with the
  scheduler of the platform later.
- **Cost**: prices per model and a `llm_cost_total` metric.
