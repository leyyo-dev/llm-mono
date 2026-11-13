# Later phases

- [1][acc] **Suites against the real providers**: not run yet for OpenAI, Qwen, Anthropic, Google,
  Mistral and Bedrock, nor for the new Azure OpenAI driver (no keys on the developer machine). Run
  them with the `LLM_{DRIVER}_*` keys of `CONTRIBUTING.md` and fix what the providers answer
  differently.
- [3][low] **Audio** as message parts (images and files are there).
- [6][low] **Computer use** of the OpenAI Responses API (`api: 'responses'` has web search and file
  search).

- [9][nth] **More drivers**: DeepSeek, Groq, xAI and Together run through `@leyyo/llm-openai` with
  a `baseUrl` today; own packages if their differences grow. Cohere, Vertex AI's Anthropic models.
- [10][low] **A retry policy of the platform**: `maxRetries` gives each library its own retries
  (none in the Ollama library, by time in Mistral's); a Leyyo retry policy with the scheduler of
  the platform, the same for every driver, comes later.
