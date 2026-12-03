<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██                          ░██                        ░██░██
░██░██                                                     ░██░██
░██░██░█████████████   ░██████  ░██        ░███████  ░████████░██    ░██
░██░██░██   ░██   ░██░██████░██ ░██░██████░██       ░██    ░██░██   ░██
░██░██░██   ░██   ░██  ░███████ ░██        ░███████ ░██    ░██░███████
░██░██░██   ░██   ░██ ░██   ░██ ░██              ░██░██   ░███░██   ░██
░██░██░██   ░██   ░██  ░█████░██░██        ░███████  ░█████░██░██    ░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 ai
🟩 ai-sdk
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-ai-sdk

Vercel AI SDK language and embedding models over the Leyyo LLMs, so `generateText`, `streamText`,
tools, `Output.object(...)`, `embed` and `embedMany` of the AI SDK run on any driver of
`@leyyo/llm`. The models implement the specification `v4` of `@ai-sdk/provider` (the one of
`ai` 7), a peer dependency.

```ts
import { generateText, embedMany } from 'ai';
import { LeyyoEmbeddingModel, LeyyoLanguageModel, LeyyoProvider } from '@leyyo/llm-ai-sdk';

const model = new LeyyoLanguageModel({ llm: 'summary' });
// without `llm`, the LLM named `main`; without `model`, the model of its options
const { text } = await generateText({ model, prompt: 'Hi' });
const { embeddings } = await embedMany({
  model: new LeyyoEmbeddingModel({ llm: 'search' }),
  values,
});
const leyyo = new LeyyoProvider({ llm: 'summary' }); // createProviderRegistry({ leyyo })
```

- **Prompt**: the system message (first only), user, assistant and tool messages; text, images,
  files and recordings (file parts of an `audio/*` type, refused by a driver without that type in
  its `audioTypes`) as bytes, base64, text or a URL (the AI SDK downloads URLs, `supportedUrls` is
  empty), reasoning parts (their signature from `providerOptions.leyyo`), tool calls and their
  results (text, JSON, errors, denials).
- **Settings**: `maxOutputTokens`, `temperature`, `topP`, `stopSequences`, `reasoning` (`low`,
  `medium`, `high`; `none` and the provider's default ask for none), function tools, the tool
  choice, JSON output (`responseFormat`, the schema and its name) and the abort signal.
- **Answers**: text (a JSON output as its parsed JSON, without a code fence), reasoning (its
  signature in `providerMetadata.leyyo`), tool calls, the finish reason, the usage (cached and
  reasoning tokens included); streaming gives the text and the reasoning as they come, the tool
  calls at the end.
- **Errors** of `@leyyo/llm` pass through unchanged: an error before the first piece of a stream
  rejects the call, a later one is an `error` part. What a Leyyo request has no place for is refused
  with the developer error `leyyo.llm.ai-sdk.unsupported`, never dropped (llm-t36, llm-t47): `topK`,
  the penalties, `seed`, the efforts `minimal`, `xhigh` and `max`, files by a provider reference,
  provider tools, tool examples, strict tools, approvals, reasoning files and other parts the model
  did not give, a system message after the first message, a description of the output, headers other
  than the AI SDK's `user-agent`, `providerOptions.leyyo` and image models. The options of other
  providers are theirs and not read.

## Environment variables

None: the package reads no environment variable.
