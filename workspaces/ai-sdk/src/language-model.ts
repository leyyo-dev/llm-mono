import type {
  JSONSchema7,
  LanguageModelV4,
  LanguageModelV4CallOptions,
  LanguageModelV4Content,
  LanguageModelV4FilePart,
  LanguageModelV4FinishReason,
  LanguageModelV4GenerateResult,
  LanguageModelV4Prompt,
  LanguageModelV4StreamPart,
  LanguageModelV4StreamResult,
  LanguageModelV4ToolResultPart,
  LanguageModelV4Usage,
  SharedV4ProviderMetadata,
} from '@ai-sdk/provider';
import type {
  LlmBase,
  LlmChatRequest,
  LlmChatResponse,
  LlmChunk,
  LlmFinish,
  LlmJsonSchema,
  LlmMessage,
  LlmTool,
  LlmToolChoice,
  LlmToolResultPart,
  LlmUsage,
  LlmUserMessage,
} from '@leyyo/llm';
import { aiSdkShared } from './shared.ts';

/** A part of a message of the user. */
type UserPart = Exclude<LlmUserMessage['content'], string>[number];
/** A part of a message of the model. */
type AssistantPart = LlmChatResponse['message']['content'][number];
/** A reasoning part of a message of the model. */
type ReasoningPart = Extract<AssistantPart, { type: 'reasoning' }>;

/** The options of an AI SDK language model over a Leyyo LLM. */
export interface LeyyoLanguageModelOptions {
  /** The Leyyo LLM, by its name in the pool (`llms`) or itself; `main` when not given. */
  readonly llm?: string | LlmBase;
  /** The model of the chats; the `model` of the LLM's options when not given. */
  readonly model?: string;
}

/** The id of the one text part of a streamed answer. */
const TEXT_ID = 'text-0';

/**
 * Aborts the request of a stream that was dropped without being read to its end or cancelled,
 * once the stream is collected: the LLM's stream waits at a chunk while nobody reads, and only
 * its signal ends the request of the provider.
 */
const DROPPED = new FinalizationRegistry<AbortController>((own) => {
  own.abort();
});

/** The efforts of the AI SDK's `reasoning` that a Leyyo request takes as they are. */
const EFFORTS = ['low', 'medium', 'high'] as const;

/**
 * A Vercel AI SDK language model (specification `v4`, the one of `ai` 7) over a Leyyo LLM, so
 * `generateText`, `streamText`, tools and `Output.object(...)` of the AI SDK run on any driver:
 * `generateText({ model: new LeyyoLanguageModel({ llm: 'summary' }), prompt })`.
 *
 * It maps text, images, files and recordings (file parts of an `audio/*` type), reasoning (its effort, its text and its signature, kept in
 * `providerMetadata.leyyo` for the next chat), tool calls and their results, function tools and the
 * tool choice, JSON output (`responseFormat`), stop texts, `maxOutputTokens`, `temperature`,
 * `topP`, the finish reason, the usage (cached and reasoning tokens included) and the abort signal;
 * the AI SDK runs the tools. URLs are downloaded by the AI SDK (`supportedUrls` is empty). The
 * answer of a JSON output is its parsed JSON, without a code fence. Errors of the LLM
 * (`@leyyo/llm`) pass through unchanged. What a Leyyo request has no place for is refused with
 * the developer error `leyyo.llm.ai-sdk.unsupported`: `topK`, penalties, `seed`, the reasoning
 * efforts `minimal`, `xhigh` and `max`, files by a provider reference, provider tools, tool
 * examples, strict tools, approvals, reasoning files and other parts the model did not give, a
 * system message after the first message, a description of the output, headers other than the AI
 * SDK's `user-agent`, and `providerOptions.leyyo`. Options of other providers are theirs and not
 * read.
 */
export class LeyyoLanguageModel implements LanguageModelV4 {
  /** The specification of the AI SDK the model implements. */
  readonly specificationVersion = 'v4';
  /** The provider, for the logs of the AI SDK. */
  readonly provider = 'leyyo';
  /** None: the AI SDK downloads images by URL and gives their bytes. */
  readonly supportedUrls: Record<string, RegExp[]> = {};
  private readonly _llm: string | LlmBase | undefined;
  private readonly _model: string | undefined;

  /** Takes the LLM and the model; the LLM is looked up at each call when given by its name. */
  constructor(options: LeyyoLanguageModelOptions = {}) {
    this._llm = options.llm;
    this._model = options.model;
  }

  /** The Leyyo LLM under it. */
  get llm(): LlmBase {
    return aiSdkShared.llmOf(this._llm);
  }

  /** The model of the chats: the one given, else the LLM's, else the name of the LLM. */
  get modelId(): string {
    return this._model ?? this.llm.model ?? this.llm.name;
  }

  /**
   * Sends a chat and gives the whole answer.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported`, and the errors of `LlmBase.chat`.
   */
  async doGenerate(options: LanguageModelV4CallOptions): Promise<LanguageModelV4GenerateResult> {
    const request = this._requestOf(options);
    const response = await this.llm.chat(request);
    return {
      content: this._contentOf(response),
      finishReason: this._finishOf(response.finish),
      usage: this._usageOf(response.usage),
      response: { modelId: response.model },
      warnings: [],
    };
  }

  /**
   * Sends a chat and gives the answer as it comes. An error before the first piece rejects the
   * call; a later one is an `error` part of the stream, as it was thrown. The wait for each piece
   * of the provider is bounded by `streamIdleTimeoutMs` of the LLM. Cancelling the stream, or
   * dropping it unread, aborts the request of the provider.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported`, and the errors of `LlmBase.stream`.
   */
  async doStream(options: LanguageModelV4CallOptions): Promise<LanguageModelV4StreamResult> {
    const request = this._requestOf(options);
    const own = new AbortController();
    const signal =
      request.signal === undefined ? own.signal : AbortSignal.any([request.signal, own.signal]);
    const chunks = this.llm.stream({ ...request, signal });
    let pending: IteratorResult<LlmChunk> | undefined;
    try {
      pending = await chunks.next();
    } catch (e) {
      own.abort();
      throw e;
    }
    let isTextOpen = false;
    let isReasoningOpen = false;
    let reasonings = 0;
    const stream = new ReadableStream<LanguageModelV4StreamPart>({
      start: (controller) => {
        controller.enqueue({ type: 'stream-start', warnings: [] });
      },
      pull: async (controller) => {
        let next: IteratorResult<LlmChunk>;
        try {
          next = pending ?? (await chunks.next());
        } catch (e) {
          DROPPED.unregister(own);
          controller.enqueue({ type: 'error', error: e });
          controller.close();
          return;
        }
        pending = undefined;
        if (next.done === true) {
          DROPPED.unregister(own);
          controller.close();
          return;
        }
        const chunk = next.value;
        if (chunk.type === 'reasoning') {
          // A reasoning block stays open until the answer is whole: its signature comes last.
          if (!isReasoningOpen) {
            isReasoningOpen = true;
            controller.enqueue({
              type: 'reasoning-start',
              id: `reasoning-${String(reasonings++)}`,
            });
          }
          controller.enqueue({
            type: 'reasoning-delta',
            id: `reasoning-${String(reasonings - 1)}`,
            delta: chunk.text,
          });
          return;
        }
        if (chunk.type === 'text') {
          isReasoningOpen = false;
          if (!isTextOpen) {
            isTextOpen = true;
            controller.enqueue({ type: 'text-start', id: TEXT_ID });
          }
          controller.enqueue({ type: 'text-delta', id: TEXT_ID, delta: chunk.text });
          return;
        }
        const response = chunk.response;
        if (isTextOpen) {
          controller.enqueue({ type: 'text-end', id: TEXT_ID });
        }
        const parts = response.message.content.filter(
          (p): p is ReasoningPart => p.type === 'reasoning',
        );
        parts.forEach((part, index) => {
          const id = `reasoning-${String(index)}`;
          if (index >= reasonings) {
            controller.enqueue({ type: 'reasoning-start', id });
          }
          const metadata = this._reasoningMetadataOf(part);
          controller.enqueue({
            type: 'reasoning-end',
            id,
            ...(metadata === undefined ? {} : { providerMetadata: metadata }),
          });
        });
        for (const call of response.toolCalls) {
          controller.enqueue({
            type: 'tool-call',
            toolCallId: call.id,
            toolName: call.name,
            input: JSON.stringify(call.input),
          });
        }
        controller.enqueue({ type: 'response-metadata', modelId: response.model });
        controller.enqueue({
          type: 'finish',
          finishReason: this._finishOf(response.finish),
          usage: this._usageOf(response.usage),
        });
        DROPPED.unregister(own);
        controller.close();
      },
      cancel: () => {
        // The abort ends a pending piece at once; awaiting return() would wait for it.
        DROPPED.unregister(own);
        own.abort();
        chunks.return(undefined).catch(() => undefined);
      },
    });
    DROPPED.register(stream, own, own);
    return { stream };
  }

  /**
   * The Leyyo request of the call options.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported`.
   */
  private _requestOf(options: LanguageModelV4CallOptions): LlmChatRequest {
    this._assertSupported(options);
    const { system, messages } = this._promptOf(options.prompt);
    const tools = (options.tools ?? []).map((t) => this._toolOf(t));
    const toolChoice = this._toolChoiceOf(options.toolChoice);
    const output = this._outputOf(options.responseFormat);
    const reasoning = this._reasoningOf(options.reasoning);
    const stop = options.stopSequences ?? [];
    return {
      messages,
      ...(this._model === undefined ? {} : { model: this._model }),
      ...(system === undefined ? {} : { system }),
      ...(tools.length === 0 ? {} : { tools }),
      ...(toolChoice === undefined || tools.length === 0 ? {} : { toolChoice }),
      ...(output === undefined ? {} : { output }),
      ...(reasoning === undefined ? {} : { reasoning }),
      ...(options.maxOutputTokens === undefined ? {} : { maxTokens: options.maxOutputTokens }),
      ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
      ...(options.topP === undefined ? {} : { topP: options.topP }),
      ...(stop.length === 0 ? {} : { stop }),
      ...(options.abortSignal === undefined ? {} : { signal: options.abortSignal }),
    };
  }

  /** @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for a setting without a place. */
  private _assertSupported(options: LanguageModelV4CallOptions): void {
    const settings = {
      topK: options.topK,
      presencePenalty: options.presencePenalty,
      frequencyPenalty: options.frequencyPenalty,
      seed: options.seed,
    };
    for (const [key, value] of Object.entries(settings)) {
      if (value !== undefined) {
        throw aiSdkShared.unsupported(
          `the setting ${key}`,
          `Leave ${key} out of the call; set what the provider needs in the options or .native(...) of the Leyyo connection.`,
        );
      }
    }
    const headers = Object.entries(options.headers ?? {}).filter(
      ([key, value]) => value !== undefined && key.toLowerCase() !== 'user-agent',
    );
    if (headers.length > 0) {
      throw aiSdkShared.unsupported(
        'headers',
        'Leave headers out of the call; give them to the client of the Leyyo connection with .native(...).',
      );
    }
    const own = options.providerOptions?.['leyyo'];
    if (own !== undefined && Object.keys(own).length > 0) {
      throw aiSdkShared.unsupported(
        'providerOptions.leyyo',
        'Leave providerOptions.leyyo out of the call; a Leyyo LLM takes no provider options.',
      );
    }
  }

  /**
   * The system prompt and the messages of a prompt.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported`.
   */
  private _promptOf(prompt: LanguageModelV4Prompt): {
    readonly system?: string;
    readonly messages: LlmMessage[];
  } {
    const systems: string[] = [];
    const messages: LlmMessage[] = [];
    for (const message of prompt) {
      switch (message.role) {
        case 'system':
          if (messages.length > 0) {
            throw aiSdkShared.unsupported(
              'a system message after the first message',
              'Give the system prompt once, before the messages (system of generateText or streamText).',
            );
          }
          systems.push(message.content);
          break;
        case 'user':
          messages.push({
            role: 'user',
            content: message.content.map((p) =>
              p.type === 'text' ? { type: 'text', text: p.text } : this._fileOf(p),
            ),
          });
          break;
        case 'assistant':
          messages.push({
            role: 'assistant',
            content: message.content.map((p): AssistantPart => {
              if (p.type === 'text') {
                return { type: 'text', text: p.text };
              }
              if (p.type === 'reasoning') {
                const own = p.providerOptions?.['leyyo'];
                const signature = own?.['signature'];
                const data = own?.['data'];
                return {
                  type: 'reasoning',
                  text: p.text,
                  ...(typeof signature === 'string' ? { signature } : {}),
                  ...(typeof data === 'string' ? { data } : {}),
                };
              }
              if (p.type === 'tool-call' && p.providerExecuted !== true) {
                return {
                  type: 'tool-call',
                  id: p.toolCallId,
                  name: p.toolName,
                  input: this._inputOf(p.input, p.toolName),
                };
              }
              throw aiSdkShared.unsupported(
                `a ${p.type} part of an assistant message`,
                'Keep only reasoning, text and tool calls of the client in the messages of the assistant.',
              );
            }),
          });
          break;
        case 'tool':
          messages.push({
            role: 'tool',
            content: message.content.map((p) => {
              if (p.type === 'tool-result') {
                return this._resultOf(p);
              }
              throw aiSdkShared.unsupported(
                'a tool approval',
                'Run the tools without needsApproval on a Leyyo LLM.',
              );
            }),
          });
          break;
      }
    }
    return { ...(systems.length === 0 ? {} : { system: systems.join('\n\n') }), messages };
  }

  /**
   * An image, a recording (an `audio/*` file) or another file, inline or by its address.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for a provider reference.
   */
  private _fileOf(part: LanguageModelV4FilePart): UserPart {
    const data = part.data;
    if (data.type === 'reference') {
      throw aiSdkShared.unsupported(
        'a file by a provider reference',
        'Give the bytes of the file (a Uint8Array or base64), its text, or its URL.',
      );
    }
    const source =
      data.type === 'url'
        ? { url: data.url.toString() }
        : {
            data:
              data.type === 'text'
                ? Buffer.from(data.text).toString('base64')
                : typeof data.data === 'string'
                  ? data.data
                  : Buffer.from(data.data).toString('base64'),
          };
    if (part.mediaType.startsWith('image/')) {
      return { type: 'image', mediaType: part.mediaType, ...source };
    }
    if (part.mediaType.startsWith('audio/')) {
      return { type: 'audio', mediaType: part.mediaType, ...source };
    }
    return {
      type: 'file',
      mediaType: part.mediaType,
      ...(part.filename === undefined ? {} : { name: part.filename }),
      ...source,
    };
  }

  /**
   * The input of a tool call, an object.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for another value.
   */
  private _inputOf(input: unknown, toolName: string): Readonly<Record<string, unknown>> {
    let value: unknown = input;
    if (typeof input === 'string') {
      try {
        value = JSON.parse(input === '' ? '{}' : input) as unknown;
      } catch {
        value = undefined;
      }
    }
    if (typeof value !== 'object' || value === null || Array.isArray(value)) {
      throw aiSdkShared.unsupported(
        `an input of the tool ${toolName} that is not an object`,
        'Give every tool an object schema, so its input is an object.',
      );
    }
    return value as Readonly<Record<string, unknown>>;
  }

  /**
   * The result of a tool, as text.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for content that is not text.
   */
  private _resultOf(part: LanguageModelV4ToolResultPart): LlmToolResultPart {
    const base = { type: 'tool-result', id: part.toolCallId, name: part.toolName } as const;
    const output = part.output;
    switch (output.type) {
      case 'text':
        return { ...base, output: output.value };
      case 'json':
        return { ...base, output: JSON.stringify(output.value) };
      case 'error-text':
        return { ...base, output: output.value, isError: true };
      case 'error-json':
        return { ...base, output: JSON.stringify(output.value), isError: true };
      case 'execution-denied':
        return { ...base, output: output.reason ?? 'The execution was denied.', isError: true };
      case 'content': {
        const texts = output.value.map((v) => {
          if (v.type !== 'text') {
            throw aiSdkShared.unsupported(
              `a ${v.type} in the result of the tool ${part.toolName}`,
              'Let the tool give text or JSON; @leyyo/llm takes tool results as text.',
            );
          }
          return v.text;
        });
        return { ...base, output: texts.join('\n') };
      }
    }
  }

  /**
   * A tool of the call.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for a provider tool, examples or strict.
   */
  private _toolOf(tool: NonNullable<LanguageModelV4CallOptions['tools']>[number]): LlmTool {
    if (tool.type === 'provider') {
      throw aiSdkShared.unsupported(
        `the provider tool ${tool.id}`,
        'Give function tools (tool({ description, inputSchema, execute })); a Leyyo LLM has no provider tools.',
      );
    }
    if (tool.inputExamples !== undefined || tool.strict === true) {
      throw aiSdkShared.unsupported(
        `the ${tool.strict === true ? 'strict mode' : 'input examples'} of the tool ${tool.name}`,
        'Leave inputExamples and strict out of the tool.',
      );
    }
    return {
      name: tool.name,
      description: tool.description ?? '',
      parameters: tool.inputSchema as LlmJsonSchema,
    };
  }

  /** The tool choice of the call. */
  private _toolChoiceOf(
    choice: LanguageModelV4CallOptions['toolChoice'],
  ): LlmToolChoice | undefined {
    if (choice === undefined) {
      return undefined;
    }
    return choice.type === 'tool' ? { name: choice.toolName } : choice.type;
  }

  /**
   * The structured output of the call.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for a description of the schema.
   */
  private _outputOf(
    format: LanguageModelV4CallOptions['responseFormat'],
  ): LlmChatRequest['output'] {
    if (format === undefined || format.type === 'text') {
      return undefined;
    }
    if (format.description !== undefined) {
      throw aiSdkShared.unsupported(
        'a description of the output',
        'Leave the description of the output out, or put it into the description of the schema.',
      );
    }
    const schema: JSONSchema7 = format.schema ?? { type: 'object' };
    return {
      schema: schema as LlmJsonSchema,
      ...(format.name === undefined ? {} : { name: format.name }),
    };
  }

  /**
   * The reasoning of the call: `low`, `medium` and `high` as they are; none for `none` and the
   * provider's default.
   * @throws {DeveloperError} `leyyo.llm.ai-sdk.unsupported` for another effort.
   */
  private _reasoningOf(
    reasoning: LanguageModelV4CallOptions['reasoning'],
  ): LlmChatRequest['reasoning'] {
    if (reasoning === undefined || reasoning === 'none' || reasoning === 'provider-default') {
      return undefined;
    }
    const effort = EFFORTS.find((e) => e === reasoning);
    if (effort === undefined) {
      throw aiSdkShared.unsupported(
        `the reasoning effort ${reasoning}`,
        'Ask for the reasoning effort low, medium or high.',
      );
    }
    return { effort };
  }

  /** The content of an answer; the parsed JSON of a structured output as its text. */
  private _contentOf(response: LlmChatResponse): LanguageModelV4Content[] {
    return response.message.content
      .flatMap((p): LanguageModelV4Content[] => {
        switch (p.type) {
          case 'reasoning': {
            const metadata = this._reasoningMetadataOf(p);
            return [
              {
                type: 'reasoning',
                text: p.text,
                ...(metadata === undefined ? {} : { providerMetadata: metadata }),
              },
            ];
          }
          case 'text':
            return response.output === undefined ? [{ type: 'text', text: p.text }] : [];
          case 'tool-call':
            return [
              {
                type: 'tool-call',
                toolCallId: p.id,
                toolName: p.name,
                input: JSON.stringify(p.input),
              },
            ];
        }
      })
      .concat(
        response.output === undefined
          ? []
          : [{ type: 'text', text: JSON.stringify(response.output) }],
      );
  }

  /** The signature and the encrypted data of a reasoning part, for the next chat. */
  private _reasoningMetadataOf(part: ReasoningPart): SharedV4ProviderMetadata | undefined {
    if (part.signature === undefined && part.data === undefined) {
      return undefined;
    }
    return {
      leyyo: {
        ...(part.signature === undefined ? {} : { signature: part.signature }),
        ...(part.data === undefined ? {} : { data: part.data }),
      },
    };
  }

  /** The finish reason of the AI SDK. */
  private _finishOf(finish: LlmFinish): LanguageModelV4FinishReason {
    return { unified: finish, raw: finish };
  }

  /** The usage of the AI SDK, with the tokens of the cache and of the reasoning. */
  private _usageOf(usage: LlmUsage): LanguageModelV4Usage {
    const cacheRead = usage.cachedInputTokens ?? 0;
    const cacheWrite = usage.cacheWriteTokens ?? 0;
    const reasoning = usage.reasoningTokens ?? 0;
    return {
      inputTokens: {
        total: usage.inputTokens,
        noCache: usage.inputTokens - cacheRead - cacheWrite,
        cacheRead,
        cacheWrite,
      },
      outputTokens: {
        total: usage.outputTokens,
        text: usage.outputTokens - reasoning,
        reasoning,
      },
    };
  }
}
