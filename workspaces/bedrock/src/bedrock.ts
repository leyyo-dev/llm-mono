import { DeveloperError, type HookSet } from '@leyyo/core';
import {
  BedrockRuntimeClient,
  ConverseCommand,
  ConverseStreamCommand,
  InvokeModelCommand,
  type BedrockRuntimeClientConfig,
  type ContentBlock,
  type ConverseRequest,
  type ImageFormat,
  type Message,
  type StopReason,
  type ToolChoice,
  type ToolConfiguration,
  type ToolUseBlock,
} from '@aws-sdk/client-bedrock-runtime';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmQuotaError,
  LlmRequestError,
  LlmSetup,
  LlmUnavailableError,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmFinish,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmHook,
  type LlmSettings,
  type LlmTextPart,
  type LlmToolCallPart,
} from '@leyyo/llm';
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
  [
    LlmUnavailableError,
    [
      'ServiceUnavailableException',
      'InternalServerException',
      'ModelTimeoutException',
      'ModelNotReadyException',
      'TimeoutError',
      'ECONNREFUSED',
      'ECONNRESET',
      'ENOTFOUND',
      'ETIMEDOUT',
      'EAI_AGAIN',
      'EPIPE',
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
 */
export class LlmBedrock extends LlmBase<BedrockRuntimeClient, LlmBedrockOptions> {
  private _callCount = 0;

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
    );
  }

  /**
   * @throws {DeveloperError} `leyyo.llm.bedrock.partial-credentials` with only one of
   * `accessKeyId` and `secretAccessKey`.
   */
  protected open(): Promise<BedrockRuntimeClient> {
    const { region, endpoint, accessKeyId, secretAccessKey, sessionToken, apiKey } =
      this.resolved();
    if ((accessKeyId === undefined) !== (secretAccessKey === undefined)) {
      throw new DeveloperError(
        'leyyo.llm.bedrock.partial-credentials',
        'Bedrock credentials need both accessKeyId and secretAccessKey',
        {
          llm: this.name,
          hint: 'An AWS access key is a pair: the id names the key and the secret signs the requests, so one is useless without the other.',
          fix: 'Set both LLM_BEDROCK_ACCESS_KEY_ID and LLM_BEDROCK_SECRET_ACCESS_KEY (or both options), or neither to use the default AWS credential chain; a credential provider goes into .native({ credentials }).',
        },
      );
    }
    const credentials =
      accessKeyId === undefined || secretAccessKey === undefined
        ? undefined
        : {
            accessKeyId,
            secretAccessKey,
            ...(sessionToken === undefined ? {} : { sessionToken }),
          };
    return Promise.resolve(
      new BedrockRuntimeClient(
        this.libraryOptionsOf<BedrockRuntimeClientConfig>({
          region,
          endpoint,
          credentials,
          token: apiKey === undefined ? undefined : { token: apiKey },
        }),
      ),
    );
  }

  protected shut(native: BedrockRuntimeClient): Promise<void> {
    native.destroy();
    return Promise.resolve();
  }

  protected async check(native: BedrockRuntimeClient): Promise<void> {
    const token = native.config.token;
    if (token === undefined) {
      await native.config.credentials();
    } else {
      await token();
    }
  }

  protected async complete(native: BedrockRuntimeClient, prompt: LlmPrompt): Promise<LlmReply> {
    const response = await native.send(new ConverseCommand(this._requestOf(prompt)), {
      abortSignal: prompt.signal,
    });
    const content: (LlmTextPart | LlmToolCallPart)[] = [];
    for (const block of response.output?.message?.content ?? []) {
      if (block.text !== undefined) {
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
      usage: {
        inputTokens: response.usage?.inputTokens ?? 0,
        outputTokens: response.usage?.outputTokens ?? 0,
      },
    };
  }

  protected async *streamReply(
    native: BedrockRuntimeClient,
    prompt: LlmPrompt,
  ): AsyncIterable<LlmDelta> {
    const response = await native.send(new ConverseStreamCommand(this._requestOf(prompt)), {
      abortSignal: prompt.signal,
    });
    const blocks = new Map<number, PendingBlock>();
    let stopReason: StopReason | undefined;
    let usage = { inputTokens: 0, outputTokens: 0 };
    for await (const event of response.stream ?? []) {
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
        } else if (delta?.toolUse !== undefined && block?.kind === 'tool') {
          block.input += delta.toolUse.input ?? '';
        }
      } else if (event.messageStop !== undefined) {
        stopReason = event.messageStop.stopReason;
      } else if (event.metadata?.usage !== undefined) {
        usage = {
          inputTokens: event.metadata.usage.inputTokens ?? 0,
          outputTokens: event.metadata.usage.outputTokens ?? 0,
        };
      }
    }
    const content = [...blocks.entries()]
      .sort(([a], [b]) => a - b)
      .flatMap(([, b]): (LlmTextPart | LlmToolCallPart)[] => {
        if (b.kind === 'text') {
          return b.text === '' ? [] : [{ type: 'text', text: b.text }];
        }
        return [this._callOf(b.id, b.name, this._parsed(b.input))];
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
    const { model, inputs, dimensions, signal } = embedding;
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
          signal,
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
          signal,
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
    const status = error.$metadata?.httpStatusCode;
    if (typeof status !== 'number') {
      return undefined;
    }
    if (status === 401 || status === 403) {
      return LlmAuthenticationError;
    }
    if (status === 429) {
      return LlmQuotaError;
    }
    if (status === 400 || status === 404 || status === 413 || status === 422) {
      return LlmRequestError;
    }
    return status === 408 || status >= 500 ? LlmUnavailableError : undefined;
  }

  /** Runs `InvokeModel` with a JSON body and gives the JSON of its answer. */
  private async _invoke(
    native: BedrockRuntimeClient,
    modelId: string,
    body: Record<string, unknown>,
    signal: AbortSignal,
  ): Promise<Record<string, unknown>> {
    const response = await native.send(
      new InvokeModelCommand({
        modelId,
        contentType: 'application/json',
        accept: 'application/json',
        body: JSON.stringify(body),
      }),
      { abortSignal: signal },
    );
    return this._parsed(response.body.transformToString());
  }

  /** A vector of the answer: numbers only. */
  private _vectorOf(value: unknown): number[] {
    return Array.isArray(value) ? value.filter((v): v is number => typeof v === 'number') : [];
  }

  /** The request of the Converse API. */
  private _requestOf(prompt: LlmPrompt): ConverseRequest {
    const inference = {
      ...(prompt.maxTokens === undefined ? {} : { maxTokens: prompt.maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { topP: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stopSequences: [...prompt.stop] }),
    };
    const toolConfig = this._toolConfigOf(prompt);
    return {
      modelId: prompt.model,
      messages: this._messagesOf(prompt.messages),
      ...(prompt.system === undefined ? {} : { system: [{ text: prompt.system }] }),
      ...(Object.keys(inference).length === 0 ? {} : { inferenceConfig: inference }),
      ...(toolConfig === undefined ? {} : { toolConfig }),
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
    return {
      tools: prompt.tools.map((t) => ({
        toolSpec: {
          name: t.name,
          description: t.description,
          inputSchema: {
            json: (t.parameters ?? { type: 'object', properties: {} }) as JsonDocument,
          },
        },
      })),
      ...(toolChoice === undefined ? {} : { toolChoice }),
    };
  }

  /** The messages of Converse: tool results in user messages, the same roles in a row joined. */
  private _messagesOf(messages: readonly LlmPromptMessage[]): Message[] {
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
    return result;
  }

  /** The content blocks of a message. */
  private _blocksOf(message: LlmPromptMessage): ContentBlock[] {
    switch (message.role) {
      case 'user':
        return message.content.map((p): ContentBlock => {
          if (p.type === 'text') {
            return { text: p.text };
          }
          const format = IMAGE_FORMATS[p.mediaType];
          if (format === undefined) {
            throw new LlmRequestError({
              llm: this.name,
              op: 'chat',
              reason: 'image-format',
              mediaType: p.mediaType,
            });
          }
          return { image: { format, source: { bytes: Buffer.from(p.data, 'base64') } } };
        });
      case 'assistant':
        return message.content.map((p): ContentBlock =>
          p.type === 'text'
            ? { text: p.text }
            : { toolUse: { toolUseId: p.id, name: p.name, input: p.input as JsonDocument } },
        );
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

  /** A tool call of the answer; an id is made when Bedrock gives none. */
  private _callOf(id: string | undefined, name: string, input: unknown): LlmToolCallPart {
    const isObject = typeof input === 'object' && input !== null && !Array.isArray(input);
    return {
      type: 'tool-call',
      id: id ?? this._newId(),
      name,
      input: isObject ? (input as Record<string, unknown>) : {},
    };
  }

  /** The JSON of a text as an object; an empty object when it is not one. */
  private _parsed(text: string): Record<string, unknown> {
    try {
      const parsed: unknown = JSON.parse(text === '' ? '{}' : text);
      return typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)
        ? (parsed as Record<string, unknown>)
        : {};
    } catch {
      // Arguments that are not JSON stay an empty object; the tool's own checks report it.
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
