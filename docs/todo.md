# Later phases

- [1][acc] **Suites against the real providers**: not run yet for OpenAI, Qwen, Anthropic, Google,
  Mistral and Bedrock, nor for the new Azure OpenAI driver (no keys on the developer machine). Run
  them with the `LLM_{DRIVER}_*` keys of `CONTRIBUTING.md` and fix what the providers answer
  differently.
- [2][low] **Zod schemas**: tools and structured output take a zod schema of `@leyyo/rule-zod` next
  to JSON Schema, turned into JSON Schema for the provider, and the tool input and the output
  validated with `validator.parse` (`zod.2.1`).
- [3][low] **Images by URL, files and PDFs** as message parts; audio later.
- [4][low] **Reasoning**: `reasoning` / thinking options (effort, budget) and the reasoning text and
  tokens in the answer.
- [5][low] **Prompt caching**: cache markers for Anthropic and Bedrock, cached tokens in the usage.
- [6][low] **OpenAI Responses API** next to Chat Completions, for the tools only it has (web
  search, file search, computer use).
- [7][low] **LangChain adapter**: `@leyyo/llm-langchain` (an `LlmBase` as a LangChain chat model),
  like `vector-langchain`.
- [8][low] **Vercel AI SDK adapter**: `@leyyo/llm-ai-sdk` (an `LlmBase` as a Vercel AI SDK language
  model), like `vector-langchain`.
- [9][nth] **More drivers**: DeepSeek, Groq, xAI and Together run through `@leyyo/llm-openai` with
  a `baseUrl` today; own packages if their differences grow. Cohere, Vertex AI's Anthropic models.
- [10][low] **Retries**: the SDKs retry on their own (`maxRetries`); a Leyyo retry policy with the
  scheduler of the platform later.
- [11][low] **Cost**: prices per model and a `llm_cost_total` metric.
