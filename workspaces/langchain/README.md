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

░██                                        ░██                 ░██
░██                                        ░██
░██ ░██████  ░████████  ░████████ ░███████ ░████████  ░██████  ░██░████████
░██      ░██ ░██    ░██░██    ░██░██    ░██░██    ░██      ░██ ░██░██    ░██
░██ ░███████ ░██    ░██░██    ░██░██       ░██    ░██ ░███████ ░██░██    ░██
░██░██   ░██ ░██    ░██░██   ░███░██    ░██░██    ░██░██   ░██ ░██░██    ░██
░██ ░█████░██░██    ░██ ░█████░██ ░███████ ░██    ░██ ░█████░██░██░██    ░██
                              ░██
                        ░███████
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 langchain
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-langchain

LangChain chat models and embeddings over the Leyyo LLMs, so chains, agents, retrievers and
`withStructuredOutput` of LangChain run on any driver of `@leyyo/llm`. `@langchain/core` is a peer
dependency.

```ts
import { HumanMessage, SystemMessage } from '@langchain/core/messages';
import { LeyyoChatModel, LeyyoEmbeddings } from '@leyyo/llm-langchain';

const model = new LeyyoChatModel({ llm: 'summary', temperature: 0.2 });
// without `llm`, the LLM named `main` (`LlmOpenai.configure(LLM_OPENAI_CONFIG).attach()`)
const answer = await model.invoke([new SystemMessage('Be short.'), new HumanMessage('Hi')]);
const withTools = model.bindTools([lookup], { tool_choice: 'any' });
const city = await model.withStructuredOutput(citySchema).invoke('The capital of Turkey');
const embeddings = new LeyyoEmbeddings({ llm: 'search', dimensions: 256 });
```

- **Messages**: system (first only), human, AI and tool messages; text, images, files and
  recordings (`image_url` with a data or an `https` URL, the standard `image`, `file` and `audio`
  blocks with base64 data or a URL, a `file` of an `audio/*` type as a recording, OpenAI's
  `input_audio`; a driver without the audio type refuses it, `audioTypes`); tool calls and their
  results (a tool message without a name takes the name of the call it answers).
- **Tools**: `bindTools` takes what LangChain's `convertToOpenAITool` takes; the tool choice is
  `auto`, `none`, `required` (`any`), a tool's name or `{ type: 'function', function: { name } }`.
- **Structured output**: `jsonSchema` (the default) and `jsonMode` ask the LLM for JSON of the
  schema (zod or JSON Schema; zod validates the answer), `functionCalling` forces a tool of the
  schema; `includeRaw` adds the message.
- **Answers**: the text (or, with reasoning, `reasoning` and `text` content blocks, the signature
  of the reasoning in `extras`, sent back with the next chat), `tool_calls`,
  `usage_metadata` (cached and reasoning tokens included) and `response_metadata.finish_reason`;
  streaming gives the text and the reasoning as they come. The call option `reasoning` asks for
  reasoning (`{ effort: 'high' }`).
- **Errors** of `@leyyo/llm` pass through unchanged; LangChain does not retry them. LangChain
  fails an aborted call with its own `AbortError`; the signal reaches the LLM too. What a Leyyo
  request has no place for is refused with the developer error `leyyo.llm.langchain.unsupported`
  (a system message after the first message, other message types, unknown content blocks, files
  by an id of the provider, tool calls without an id, invalid tool calls, tool results that are
  not text), never dropped (llm-t201, llm-t205).

## Environment variables

None: the package reads no environment variable.
