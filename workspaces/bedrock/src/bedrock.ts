import { networkErrors, type HookSet } from '@leyyo/core';
import { awsCredentials } from '@leyyo/cloud-aws';
import type {
  BedrockRuntimeClient,
  AudioFormat,
  BedrockRuntimeClientConfig,
  ContentBlock,
  ConverseRequest,
  DocumentFormat,
  ImageFormat,
  Message,
  StopReason,
  SystemContentBlock,
  Tool,
  ToolChoice,
  ToolConfiguration,
  ToolUseBlock,
} from '@aws-sdk/client-bedrock-runtime';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmQuotaError,
  LlmRequestError,
  LlmSetup,
  LlmTimeoutError,
  LlmUnavailableError,
  type LlmAssistantPart,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmFilePart,
  type LlmFinish,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmHook,
  type LlmSettings,
  type LlmToolCallPart,
  type LlmTransport,
} from '@leyyo/llm';
import { bedrockLibrary } from './bedrock-library.ts';
import { LlmBedrockConfig, type LlmBedrockOptions } from './config/bedrock.config.ts';

/**
 * The setup of `LlmBedrock`: `.configure(...)`, `.native(...)` with the config of the
 * `BedrockRuntimeClient` (`credentials` as a provider, `maxAttempts`, `requestHandler`, ...; the
 * region, the endpoint, the credentials and the API key of the options win), `.attach()`.
 */
export class LlmBedrockSetup extends LlmSetup<
  LlmBedrock,
  LlmBedrockOptions,
  LlmBedrockOptions,
  BedrockRuntimeClientConfig
> {}

/** The Bedrock stop reasons, as the reasons of the base. */
const FINISHES: Readonly<Record<string, LlmFinish>> = {
  end_turn: 'stop',
  stop_sequence: 'stop',
  max_tokens: 'length',
  model_context_window_exceeded: 'length',
  tool_use: 'tool-calls',
  guardrail_intervened: 'content-filter',
  content_filtered: 'content-filter',
};

/** The image formats of the Converse API, by media type. */
const IMAGE_FORMATS: Readonly<Record<string, ImageFormat>> = {
  'image/png': 'png',
  'image/jpeg': 'jpeg',
  'image/jpg': 'jpeg',
  'image/gif': 'gif',
  'image/webp': 'webp',
};

/** The document formats of the Converse API, by media type. */
const DOCUMENT_FORMATS: Readonly<Record<string, DocumentFormat>> = {
  'application/pdf': 'pdf',
  'text/csv': 'csv',
  'application/msword': 'doc',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
  'application/vnd.ms-excel': 'xls',
  'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',
  'text/html': 'html',
  'text/plain': 'txt',
  'text/markdown': 'md',
};

/** The audio formats of the Converse API, by media type. */
const AUDIO_FORMATS: Readonly<Record<string, AudioFormat>> = {
  'audio/aac': 'aac',
  'audio/x-aac': 'x-aac',
  'audio/flac': 'flac',
  'audio/mp4': 'm4a',
  'audio/x-m4a': 'm4a',
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
  'audio/ogg': 'ogg',
  'audio/opus': 'opus',
  'audio/pcm': 'pcm',
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/webm': 'webm',
};

/** The block that ends a cached prefix. */
const CACHE_POINT = { cachePoint: { type: 'default' } } as const;

/** The most tokens of the answer on top of a thinking budget when the call gives no `maxTokens`. */
const ANSWER_TOKENS = 4096;

/** The error names of the AWS SDK and of Node.js, by the error class of the base. */
const ERROR_NAMES: readonly (readonly [LlmErrorClass, readonly string[]])[] = [
  [LlmQuotaError, ['ThrottlingException', 'ServiceQuotaExceededException']],
  [
    LlmAuthenticationError,
    [
      'AccessDeniedException',
      'UnrecognizedClientException',
      'ExpiredTokenException',
      'InvalidSignatureException',
      'CredentialsProviderError',
      'TokenProviderError',
    ],
  ],
  [LlmRequestError, ['ValidationException', 'ResourceNotFoundException']],
  [LlmTimeoutError, ['ModelTimeoutException', 'TimeoutError']],
  [
    LlmUnavailableError,
    [
      'ServiceUnavailableException',
      'InternalServerException',
      'ModelNotReadyException',
      'ERR_HTTP2_STREAM_CANCEL',
      'ERR_HTTP2_SESSION_ERROR',
      'ERR_HTTP2_GOAWAY_SESSION',
    ],
  ],
];

/** A JSON value as the AWS SDK types it. */
type JsonDocument = NonNullable<ToolUseBlock['input']>;

/** Cohere takes at most this many texts per call. */
const COHERE_MAX_TEXTS = 96;

/** A content block of the answer while it streams in, by its index. */
type PendingBlock =
  | { readonly kind: 'text'; text: string }
  | { readonly kind: 'reasoning'; text: string; signature: string; data: string }
  | { readonly kind: 'tool'; readonly id: string; readonly name: string; input: string };

/**
 * A model of Amazon Bedrock, on the Converse API:
 * `LlmBedrock.create().configure(LLM_BEDROCK_CONFIG).attach()` reads `LLM_BEDROCK_*`,
 * `.configure({ region: 'eu-central-1', model: 'amazon.nova-micro-v1:0', embeddingModel:
 * 'amazon.titan-embed-text-v2:0' })` takes the options. The differences from the OpenAI driver:
 * - Converse has no `none` tool choice: with `none` the tool choice is left out, and so are the
 *   tools when the history has no tool calls or results (Converse needs the tools then), so the
 *   model may still call one in that case.
 * - Structured output is the native `outputConfig.textFormat` (`json_schema`); a model without
 *   it fails with `LlmRequestError`.
 * - Tool results go back as `toolResult` blocks of a user message (`status: 'error'` when they
 *   failed); messages of the same role in a row are joined, as Converse alternates them.
 * - The model of the answer is the requested model id; Converse does not name it.
 * - Embeddings run on `InvokeModel` for the families Amazon Titan Text (`amazon.titan-embed-*`,
 *   one call per text) and Cohere Embed (`cohere.embed-*`, 96 texts per call, no token count);
 *   another model is `LlmRequestError`.
 * - `ping` makes no call to Bedrock (the runtime API has no cheap one): it resolves the
 *   credentials (or the token, when `apiKey` is given), so missing or broken ones fail.
 * - Images go inline only; files are Converse documents (PDF, CSV, Word, Excel, HTML, text,
 *   Markdown), inline, named after their `name` (letters, digits, spaces, `-`, `()`, `[]`; other
 *   characters become `-`) or `document-<n>`. Recordings are Converse audio blocks (AAC, FLAC,
 *   M4A, MP3, OGG, Opus, PCM, WAV, WebM), inline, for the models that hear (Nova Sonic, ...).
 * - `reasoning` is the extended thinking of the Anthropic models
 *   (`additionalModelRequestFields.thinking` with `budget_tokens`, the budget of the effort when
 *   only an effort is given; without `maxTokens` 4096 tokens of answer on top); another model is
 *   `LlmRequestError`. The reasoning of any model comes back as reasoning parts, signed, and goes
 *   back with the next chat.
 * - `promptCache` adds a `cachePoint` after the system prompt, the tools and the message before
 *   the last. The input tokens include those read from and written to the cache.
 * - `maxRetries` is the client's `maxAttempts` (one more).
 */
export class LlmBedrock extends LlmBase<BedrockRuntimeClient, LlmBedrockOptions> {
  private _callCount = 0;

  /** @inheritDoc */
  override get fileTypes(): readonly string[] {
    return Object.keys(DOCUMENT_FORMATS);
  }

  /** @inheritDoc */
  override get audioTypes(): readonly string[] {
    return Object.keys(AUDIO_FORMATS);
  }

  /** @inheritDoc */
  override get hasReasoning(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasReasoningBudget(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasPromptCache(): boolean {
    return true;
  }

  private constructor(
    name: string,
    settings: LlmSettings<LlmBedrockOptions, LlmBedrockOptions>,
    library: BedrockRuntimeClientConfig | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('bedrock', name, settings, library, hooks);
  }

  /** The setup of a Bedrock model. */
  static create(name?: string): LlmBedrockSetup {
    return new LlmBedrockSetup(
      name,
      (settings, n, library, hooks) => new LlmBedrock(n, settings, library, hooks),
      LlmBedrockConfig,
      'LlmBedrock',
    );
  }

  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: LlmBedrockOptions): readonly LlmTransport[] {
    const address = options.endpoint ?? this.nativeOption('endpoint');
    return typeof address === 'string' ? [{ address }] : [];
  }

  /**
   * @throws {DeveloperError} `leyyo.cloud.aws.partial-credentials`, `.conflicting-credentials` or
   * `.missing-role` when the credential options don't fit together (`@leyyo/cloud-aws`).
   */
  protected async open(): Promise<BedrockRuntimeClient> {
    const options = this.resolved();
    const { region, endpoint, apiKey, maxRetries } = options;
    const credentials = awsCredentials.sdkProviderOf(options);
    const config = this.libraryOptionsOf<BedrockRuntimeClientConfig>({
      region,
      endpoint,
      credentials,
      token: apiKey === undefined ? undefined : { token: apiKey },
      maxAttempts: maxRetries === undefined ? undefined : maxRetries + 1,
    });
    // Loaded on the first open: an application whose connections never open never loads it.
    const sdk = await bedrockLibrary.load();
    return new sdk.BedrockRuntimeClient(config);
  }

  protected shut(native: BedrockRuntimeClient): Promise<void> {
    native.destroy();
    return Promise.resolve();
  }

  // No request to Bedrock: the credentials are resolved (a provider may still call out, e.g. to
  // the instance metadata); the race of the base bounds it with pingTimeoutMs.
  protected async check(native: BedrockRuntimeClient): Promise<void> {
    const token = native.config.token;
    if (token === undefined) {
      await native.config.credentials();
    } else {
      await token();
    }
  }

  protected async complete(native: BedrockRuntimeClient, prompt: LlmPrompt): Promise<LlmReply> {
    // Loaded already, when the connection opened.
    const { ConverseCommand } = await bedrockLibrary.load();
    const response = await native.send(
      new ConverseCommand(this._requestOf(prompt)),
      this._sendOptionsOf(prompt),
    );
    const content: LlmAssistantPart[] = [];
    for (const block of response.output?.message?.content ?? []) {
      const reasoning = block.reasoningContent;
      if (reasoning !== undefined) {
        const redacted = reasoning.redactedContent;
        const given = reasoning.reasoningText;
        if (redacted !== undefined) {
          content.push({
            type: 'reasoning',
            text: '',
            data: Buffer.from(redacted).toString('base64'),
          });
        } else if (given !== undefined) {
          content.push({
            type: 'reasoning',
            text: given.text ?? '',
            ...(given.signature === undefined ? {} : { signature: given.signature }),
          });
        }
      } else if (block.text !== undefined) {
        if (block.text !== '') {
          content.push({ type: 'text', text: block.text });
        }
      } else if (block.toolUse !== undefined) {
        content.push(
          this._callOf(block.toolUse.toolUseId, block.toolUse.name ?? '', block.toolUse.input),
        );
      }
    }
    return {
      model: prompt.model,
      content,
      finish: this._finishOf(response.stopReason),
      usage: this._usageOf(response.usage),
    };
  }

  protected async *streamReply(
    native: BedrockRuntimeClient,
    prompt: LlmPrompt,
  ): AsyncIterable<LlmDelta> {
    // Without requestTimeout: the HTTP/2 handler ends an idle event stream quietly, as if it were
    // complete; the idle timeout of the base aborts it through the signal instead.
    const { ConverseStreamCommand } = await bedrockLibrary.load();
    const response = await native.send(new ConverseStreamCommand(this._requestOf(prompt)), {
      abortSignal: prompt.signal,
    });
    const blocks = new Map<number, PendingBlock>();
    let stopReason: StopReason | undefined;
    let isStopped = false;
    let usage: LlmReply['usage'] = { inputTokens: 0, outputTokens: 0 };
    for await (const event of response.stream ?? []) {
      // Every event resets the idle timer of the base, also one that brings no text.
      yield { type: 'text', text: '' };
      if (event.contentBlockStart !== undefined) {
        const tool = event.contentBlockStart.start?.toolUse;
        if (tool !== undefined) {
          blocks.set(event.contentBlockStart.contentBlockIndex ?? blocks.size, {
            kind: 'tool',
            id: tool.toolUseId ?? this._newId(),
            name: tool.name ?? '',
            input: '',
          });
        }
      } else if (event.contentBlockDelta !== undefined) {
        const index = event.contentBlockDelta.contentBlockIndex ?? 0;
        const delta = event.contentBlockDelta.delta;
        const block = blocks.get(index);
        if (delta?.text !== undefined) {
          if (block?.kind === 'text') {
            block.text += delta.text;
          } else {
            blocks.set(index, { kind: 'text', text: delta.text });
          }
          yield { type: 'text', text: delta.text };
        } else if (delta?.reasoningContent !== undefined) {
          const pending =
            block?.kind === 'reasoning'
              ? block
              : { kind: 'reasoning' as const, text: '', signature: '', data: '' };
          blocks.set(index, pending);
          const { text, signature, redactedContent } = delta.reasoningContent;
          if (text !== undefined && text !== '') {
            pending.text += text;
            yield { type: 'reasoning', text };
          }
          pending.signature += signature ?? '';
          if (redactedContent !== undefined) {
            pending.data += Buffer.from(redactedContent).toString('base64');
          }
        } else if (delta?.toolUse !== undefined && block?.kind === 'tool') {
          block.input += delta.toolUse.input ?? '';
        }
      } else if (event.messageStop !== undefined) {
        isStopped = true;
        stopReason = event.messageStop.stopReason;
      } else if (event.metadata?.usage !== undefined) {
        usage = this._usageOf(event.metadata.usage);
      }
    }
    if (!isStopped) {
      throw this.truncated();
    }
    const content = [...blocks.entries()]
      .sort(([a], [b]) => a - b)
      .flatMap(([, b]): LlmAssistantPart[] => {
        if (b.kind === 'text') {
          return b.text === '' ? [] : [{ type: 'text', text: b.text }];
        }
        if (b.kind === 'reasoning') {
          return [
            {
              type: 'reasoning',
              text: b.text,
              ...(b.signature === '' ? {} : { signature: b.signature }),
              ...(b.data === '' ? {} : { data: b.data }),
            },
          ];
        }
        return [this._callOf(b.id, b.name, b.input)];
      });
    yield {
      type: 'reply',
      reply: { model: prompt.model, content, finish: this._finishOf(stopReason), usage },
    };
  }

  protected async embedTexts(
    native: BedrockRuntimeClient,
    embedding: LlmEmbedding,
  ): Promise<LlmEmbedded> {
    const { model, inputs, dimensions } = embedding;
    const vectors: number[][] = [];
    let inputTokens = 0;
    if (model.includes('amazon.titan-embed')) {
      const isV1 = model.includes('titan-embed-text-v1');
      for (const inputText of inputs) {
        const body = await this._invoke(
          native,
          model,
          isV1
            ? { inputText }
            : { inputText, normalize: true, ...(dimensions === undefined ? {} : { dimensions }) },
          embedding,
        );
        vectors.push(this._vectorOf(body['embedding']));
        inputTokens +=
          typeof body['inputTextTokenCount'] === 'number' ? body['inputTextTokenCount'] : 0;
      }
    } else if (model.includes('cohere.embed')) {
      for (let start = 0; start < inputs.length; start += COHERE_MAX_TEXTS) {
        const body = await this._invoke(
          native,
          model,
          {
            texts: inputs.slice(start, start + COHERE_MAX_TEXTS),
            input_type: 'search_document',
            ...(dimensions === undefined ? {} : { output_dimension: dimensions }),
          },
          embedding,
        );
        // Cohere Embed v3 gives a list of vectors; v4 an object with the list under `float`.
        const given = body['embeddings'];
        const list: unknown =
          Array.isArray(given) || typeof given !== 'object' || given === null
            ? given
            : (given as Record<string, unknown>)['float'];
        vectors.push(...(Array.isArray(list) ? list : []).map((v) => this._vectorOf(v)));
      }
    } else {
      throw new LlmRequestError({ llm: this.name, op: 'embed', model, reason: 'embedding-family' });
    }
    return { model, vectors, inputTokens };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (typeof e !== 'object' || e === null) {
      return undefined;
    }
    const error = e as {
      name?: unknown;
      code?: unknown;
      $metadata?: { httpStatusCode?: unknown };
    };
    for (const [cls, names] of ERROR_NAMES) {
      if (names.includes(String(error.name)) || names.includes(String(error.code))) {
        return cls;
      }
    }
    if (typeof error.code === 'string' && networkErrors.codes.has(error.code)) {
      return LlmUnavailableError;
    }
    const status = error.$metadata?.httpStatusCode;
    if (typeof status !== 'number') {
      return undefined;
    }
    return this.statusClassOf(status);
  }

  /** Runs `InvokeModel` with a JSON body and gives the JSON of its answer. */
  private async _invoke(
    native: BedrockRuntimeClient,
    modelId: string,
    body: Record<string, unknown>,
    call: { readonly signal: AbortSignal; readonly timeoutMs?: number },
  ): Promise<Record<string, unknown>> {
    const { InvokeModelCommand } = await bedrockLibrary.load();
    const response = await native.send(
      new InvokeModelCommand({
        modelId,
        contentType: 'application/json',
        accept: 'application/json',
        body: JSON.stringify(body),
      }),
      this._sendOptionsOf(call),
    );
    return this._parsed(response.body.transformToString());
  }

  /**
   * The options of `send` without streaming: the signal, and the timeout of the call when one is
   * on as `requestTimeout`, which the HTTP/2 handler of the client applies as the longest time
   * without data on the request (here the whole call, as the answer comes at once).
   */
  private _sendOptionsOf(call: { readonly signal: AbortSignal; readonly timeoutMs?: number }): {
    abortSignal: AbortSignal;
    requestTimeout?: number;
  } {
    return {
      abortSignal: call.signal,
      ...(call.timeoutMs === undefined ? {} : { requestTimeout: call.timeoutMs }),
    };
  }

  /** A vector of the answer: numbers only. */
  private _vectorOf(value: unknown): number[] {
    return Array.isArray(value) ? value.filter((v): v is number => typeof v === 'number') : [];
  }

  /** The usage of Converse: the input with the tokens of the cache. */
  private _usageOf(
    usage:
      | {
          inputTokens?: number | undefined;
          outputTokens?: number | undefined;
          cacheReadInputTokens?: number | undefined;
          cacheWriteInputTokens?: number | undefined;
        }
      | undefined,
  ): LlmReply['usage'] {
    const read = usage?.cacheReadInputTokens ?? 0;
    const written = usage?.cacheWriteInputTokens ?? 0;
    return {
      inputTokens: (usage?.inputTokens ?? 0) + read + written,
      outputTokens: usage?.outputTokens ?? 0,
      cachedInputTokens: read,
      cacheWriteTokens: written,
    };
  }

  /**
   * The extended thinking of a request, for the Anthropic models.
   * @throws {LlmRequestError} for reasoning on another model.
   */
  private _thinkingOf(prompt: LlmPrompt): number | undefined {
    if (prompt.reasoning === undefined) {
      return undefined;
    }
    if (!prompt.model.includes('anthropic.')) {
      throw new LlmRequestError({
        llm: this.name,
        op: 'chat',
        model: prompt.model,
        reason: 'reasoning-family',
      });
    }
    return this.budgetOf(prompt.reasoning);
  }

  /** The request of the Converse API. */
  private _requestOf(prompt: LlmPrompt): ConverseRequest {
    const budget = this._thinkingOf(prompt);
    const maxTokens =
      prompt.maxTokens ?? (budget === undefined ? undefined : budget + ANSWER_TOKENS);
    const isCached = prompt.promptCache;
    const inference = {
      ...(maxTokens === undefined ? {} : { maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { topP: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stopSequences: [...prompt.stop] }),
    };
    const toolConfig = this._toolConfigOf(prompt);
    const system: SystemContentBlock[] =
      prompt.system === undefined
        ? []
        : [{ text: prompt.system }, ...(isCached ? [CACHE_POINT] : [])];
    return {
      modelId: prompt.model,
      messages: this._messagesOf(prompt.messages, isCached),
      ...(system.length === 0 ? {} : { system }),
      ...(Object.keys(inference).length === 0 ? {} : { inferenceConfig: inference }),
      ...(toolConfig === undefined ? {} : { toolConfig }),
      ...(budget === undefined
        ? {}
        : {
            additionalModelRequestFields: {
              thinking: { type: 'enabled', budget_tokens: budget },
            },
          }),
      ...(prompt.output === undefined
        ? {}
        : {
            outputConfig: {
              textFormat: {
                type: 'json_schema',
                structure: {
                  jsonSchema: {
                    name: prompt.output.name,
                    schema: JSON.stringify(prompt.output.schema),
                  },
                },
              },
            },
          }),
    };
  }

  /** The tools and the tool choice; none with `none` when the history has no tool blocks. */
  private _toolConfigOf(prompt: LlmPrompt): ToolConfiguration | undefined {
    if (prompt.tools.length === 0) {
      return undefined;
    }
    const choice = prompt.toolChoice;
    const hasToolBlocks = prompt.messages.some(
      (m) => m.role === 'tool' || m.content.some((p) => p.type === 'tool-call'),
    );
    if (choice === 'none' && !hasToolBlocks) {
      return undefined;
    }
    const toolChoice: ToolChoice | undefined =
      choice === 'none'
        ? undefined
        : choice === 'auto'
          ? { auto: {} }
          : choice === 'required'
            ? { any: {} }
            : { tool: { name: choice.name } };
    const tools: Tool[] = prompt.tools.map((t) => ({
      toolSpec: {
        name: t.name,
        description: t.description,
        inputSchema: {
          json: (t.parameters ?? { type: 'object', properties: {} }) as JsonDocument,
        },
      },
    }));
    return {
      tools: prompt.promptCache ? [...tools, CACHE_POINT] : tools,
      ...(toolChoice === undefined ? {} : { toolChoice }),
    };
  }

  /**
   * The messages of Converse: tool results in user messages, the same roles in a row joined; with
   * the cache, a cache point ends the message before the last.
   */
  private _messagesOf(messages: readonly LlmPromptMessage[], isCached: boolean): Message[] {
    const result: Message[] = [];
    for (const message of messages) {
      const role = message.role === 'assistant' ? 'assistant' : 'user';
      const blocks = this._blocksOf(message);
      const last = result.at(-1);
      if (last?.role === role) {
        last.content = [...(last.content ?? []), ...blocks];
      } else {
        result.push({ role, content: blocks });
      }
    }
    const before = result.at(-2);
    if (isCached && before !== undefined) {
      before.content = [...(before.content ?? []), CACHE_POINT];
    }
    return result;
  }

  /** The content blocks of a message. */
  private _blocksOf(message: LlmPromptMessage): ContentBlock[] {
    switch (message.role) {
      case 'user':
        return message.content.map((p, index): ContentBlock => {
          if (p.type === 'text') {
            return { text: p.text };
          }
          if (p.type === 'file') {
            return this._documentOf(p, index);
          }
          if (p.type === 'audio') {
            // The base takes only the types of AUDIO_FORMATS, inline.
            const audio = AUDIO_FORMATS[p.mediaType] ?? 'wav';
            return {
              audio: { format: audio, source: { bytes: Buffer.from(p.data ?? '', 'base64') } },
            };
          }
          const format = p.mediaType === undefined ? undefined : IMAGE_FORMATS[p.mediaType];
          if (format === undefined) {
            throw new LlmRequestError({
              llm: this.name,
              op: 'chat',
              reason: 'image-format',
              mediaType: p.mediaType,
            });
          }
          return { image: { format, source: { bytes: Buffer.from(p.data ?? '', 'base64') } } };
        });
      case 'assistant':
        return message.content.flatMap((p): ContentBlock[] => {
          switch (p.type) {
            case 'reasoning':
              // Reasoning goes back signed; reasoning of another provider has no signature.
              return p.data !== undefined
                ? [{ reasoningContent: { redactedContent: Buffer.from(p.data, 'base64') } }]
                : p.signature === undefined
                  ? []
                  : [
                      {
                        reasoningContent: {
                          reasoningText: { text: p.text, signature: p.signature },
                        },
                      },
                    ];
            case 'text':
              return [{ text: p.text }];
            case 'tool-call':
              return [
                { toolUse: { toolUseId: p.id, name: p.name, input: p.input as JsonDocument } },
              ];
          }
        });
      case 'tool':
        return message.content.map((r): ContentBlock => ({
          toolResult: {
            toolUseId: r.id,
            content: [{ text: r.output }],
            ...(r.isError === true ? { status: 'error' } : {}),
          },
        }));
    }
  }

  /** A document block of an inline file, named as Converse allows. */
  private _documentOf(file: LlmFilePart, index: number): ContentBlock {
    const given = file.name ?? `document-${String(index + 1)}`;
    const name = given.replace(/[^A-Za-z0-9\s\-()[\]]/g, '-').replace(/\s+/g, ' ');
    return {
      document: {
        format: DOCUMENT_FORMATS[file.mediaType],
        name,
        source: { bytes: Buffer.from(file.data ?? '', 'base64') },
      },
    };
  }

  /**
   * A tool call of the answer (its input an object, or streamed JSON text); an id is made when
   * Bedrock gives none.
   * @throws {LlmOutputError} for an input that is not a JSON object.
   */
  private _callOf(id: string | undefined, name: string, input: unknown): LlmToolCallPart {
    return this.toolCallOf(id ?? this._newId(), name, input);
  }

  /** The JSON of an InvokeModel answer as an object; an empty object when it is not one. */
  private _parsed(text: string): Record<string, unknown> {
    try {
      const parsed: unknown = JSON.parse(text === '' ? '{}' : text);
      return typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)
        ? (parsed as Record<string, unknown>)
        : {};
    } catch {
      // An answer that is not JSON has no vectors; the count check of embed reports it.
      return {};
    }
  }

  private _newId(): string {
    this._callCount += 1;
    return `call_${String(this._callCount)}`;
  }

  private _finishOf(reason: StopReason | undefined): LlmFinish {
    return FINISHES[reason ?? 'end_turn'] ?? 'other';
  }
}
