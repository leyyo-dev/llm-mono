import type * as OpenaiSdk from 'openai';
import type { ClientOptions, OpenAI } from 'openai';
import type {
  ChatCompletionContentPart,
  ChatCompletionCreateParamsNonStreaming,
  ChatCompletionMessageParam,
  ChatCompletionToolChoiceOption,
} from 'openai/resources/chat/completions';
import type {
  Response,
  ResponseComputerToolCall,
  ResponseCreateParamsNonStreaming,
  ResponseInputContent,
  ResponseInputItem,
  Tool as ResponsesTool,
  ToolChoiceFunction,
  ToolChoiceOptions,
} from 'openai/resources/responses/responses';
import { DeveloperError, type HookSet } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmSetup,
  LlmTimeoutError,
  LlmUnavailableError,
  type LlmAssistantPart,
  type LlmAudioPart,
  type LlmCheck,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmFinish,
  type LlmFilePart,
  type LlmImagePart,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReasoning,
  type LlmReply,
  type LlmHook,
  type LlmJsonSchema,
  type LlmSettings,
  type LlmToolCallPart,
  type LlmToolResultPart,
  type LlmTransport,
} from '@leyyo/llm';

import { openaiComputer } from './computer.ts';
import { openaiLibrary } from './openai-library.ts';
import { LlmOpenaiConfig, type LlmOpenaiOptions } from './config/openai.config.ts';
import { OpenaiComputerEnvironmentItems } from './openai-computer-environment.ts';
import type { OpenaiPreset } from './openai-preset.ts';
import type {
  OpenaiComputerAction,
  OpenaiComputerCall,
  OpenaiComputerOutput,
  OpenaiSafetyCheck,
} from './types.ts';

/**
 * The setup of `LlmOpenai` (and of a driver on its protocol): `.configure(...)`, `.native(...)`
 * with the options of the `OpenAI` client (`maxRetries`, `fetch`, `defaultHeaders`, ...; the API
 * key, the address, the organization and the project of the options win), `.attach()`.
 */
export class LlmOpenaiSetup<
  D extends LlmOpenai = LlmOpenai,
  O extends LlmOpenaiOptions = LlmOpenaiOptions,
  L extends ClientOptions = ClientOptions,
> extends LlmSetup<D, O, O, L> {}

/** The usage of the Chat Completions API, with the details OpenAI gives. */
interface ChatUsage {
  readonly prompt_tokens: number;
  readonly completion_tokens: number;
  readonly prompt_tokens_details?: { readonly cached_tokens?: number | null } | null;
  readonly completion_tokens_details?: { readonly reasoning_tokens?: number | null } | null;
}

/**
 * The reasoning text compatible servers add to a message or a delta (DeepSeek, Qwen, vLLM,
 * Ollama).
 */
interface ReasoningText {
  readonly reasoning_content?: unknown;
  readonly reasoning?: unknown;
}

/** A tool call while it streams in: its id and name come first, its arguments in pieces. */
interface PendingCall {
  id: string;
  name: string;
  arguments: string;
}

/** The formats of `input_audio`, by media type. */
/** The address of the API of every preset (`preset` of the options). */
export const OPENAI_PRESET_URLS: Readonly<Record<OpenaiPreset, string>> = {
  deepseek: 'https://api.deepseek.com/v1',
  groq: 'https://api.groq.com/openai/v1',
  openrouter: 'https://openrouter.ai/api/v1',
  together: 'https://api.together.xyz/v1',
  xai: 'https://api.x.ai/v1',
};

const AUDIO_FORMATS: Readonly<Record<string, 'wav' | 'mp3'>> = {
  'audio/wav': 'wav',
  'audio/x-wav': 'wav',
  'audio/wave': 'wav',
  'audio/mpeg': 'mp3',
  'audio/mp3': 'mp3',
};

/** An action of a computer call as the Responses API gives it. */
type WireAction = NonNullable<ResponseComputerToolCall['action']>;

/**
 * The error classes of an API error without a status (an error event in a stream), by its `type`
 * or `code`.
 */
const ERROR_TYPES: Readonly<Record<string, LlmErrorClass>> = {
  rate_limit_exceeded: LlmQuotaError,
  insufficient_quota: LlmQuotaError,
  server_error: LlmUnavailableError,
  service_unavailable: LlmUnavailableError,
  overloaded: LlmUnavailableError,
  timeout: LlmTimeoutError,
  invalid_request_error: LlmRequestError,
  context_length_exceeded: LlmRequestError,
  model_not_found: LlmRequestError,
  authentication_error: LlmAuthenticationError,
  invalid_api_key: LlmAuthenticationError,
  permission_error: LlmAuthenticationError,
};

const FINISHES: Readonly<Record<string, LlmFinish>> = {
  stop: 'stop',
  length: 'length',
  tool_calls: 'tool-calls',
  function_call: 'tool-calls',
  content_filter: 'content-filter',
};

/**
 * A model of OpenAI, or of a server with the OpenAI chat API:
 * `LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach()` reads `LLM_OPENAI_*`,
 * `.configure({ apiKey, model: 'gpt-5-mini', embeddingModel: 'text-embedding-3-small' })` takes
 * the options. It runs on the Chat Completions API, which the compatible servers share; drivers of
 * other providers with a compatible API (`@leyyo/llm-qwen`, `@leyyo/llm-azure-openai`) extend it.
 * Structured output is a `json_schema` response format, the limit of the answer
 * `max_completion_tokens`; a driver changes them in `outputOf` and `tokenLimitOf`. The client
 * never reads an environment variable itself: what the options leave out is `null` for it.
 *
 * With `api: 'responses'` it runs on OpenAI's Responses API instead: the system prompt is its
 * `instructions`, structured output its `text.format`, the reasoning comes back as its summary,
 * and the built-in tools are there (`webSearch`, `fileSearchStores`); it has no stop sequences.
 *
 * Images go by URL or inline, PDFs inline (`file_data`; by URL on the Responses API), wav and mp3
 * recordings inline as `input_audio` (Chat Completions only). With `computerUse` (Responses only)
 * the model drives a computer through `openaiComputer`: its calls are tool calls named
 * `computer`, their results carry the screenshot. `reasoning`
 * is `reasoning_effort` (Responses: `reasoning.effort` with an `auto` summary); compatible
 * servers that give their reasoning text (`reasoning_content`, `reasoning`) have it in the
 * answer. Prompt caching is OpenAI's own, on every prompt: `promptCache` changes nothing, and
 * the cached and reasoning tokens come in the usage. `maxRetries` is the client's.
 */
export class LlmOpenai<O extends LlmOpenaiOptions = LlmOpenaiOptions> extends LlmBase<OpenAI, O> {
  /** The most texts one request of the provider embeds; longer lists are sent in parts. */
  protected readonly maxEmbedInputs: number = 2048;

  /** @inheritDoc */
  override get hasImageUrls(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get fileTypes(): readonly string[] {
    return ['application/pdf'];
  }

  /** @inheritDoc */
  override get hasFileUrls(): boolean {
    return this.resolved().api === 'responses';
  }

  /** @inheritDoc */
  override get audioTypes(): readonly string[] {
    return this.resolved().api === 'responses' ? [] : Object.keys(AUDIO_FORMATS);
  }

  /** @inheritDoc */
  override get hasReasoning(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasPromptCache(): boolean {
    return true;
  }

  /** The setup of an OpenAI model. */
  static create(name?: string): LlmOpenaiSetup {
    return new LlmOpenaiSetup<LlmOpenai, LlmOpenaiOptions>(
      name,
      (settings, n, library, hooks) =>
        new LlmOpenai<LlmOpenaiOptions>('openai', n, settings, library, hooks),
      LlmOpenaiConfig,
      'LlmOpenai',
    );
  }

  /** Takes the options of the setup; a driver on the same protocol passes its own `tech`. */
  protected constructor(
    tech: string,
    name: string,
    settings: LlmSettings<O, O>,
    library: ClientOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super(tech, name, settings, library, hooks);
  }

  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: O): readonly LlmTransport[] {
    const address =
      options.baseUrl ??
      this.nativeOption('baseURL') ??
      (options.preset === undefined ? undefined : OPENAI_PRESET_URLS[options.preset]);
    return typeof address === 'string' ? [{ address }] : [];
  }

  /**
   * @throws {DeveloperError} `leyyo.llm.openai.responses-only` with a built-in tool on the Chat
   * Completions API.
   */
  protected async open(): Promise<OpenAI> {
    const options = this.resolved();
    const hasBuiltIns =
      options.webSearch === true ||
      (options.fileSearchStores ?? []).length > 0 ||
      options.computerUse !== undefined;
    if (hasBuiltIns && options.api !== 'responses') {
      throw new DeveloperError(
        'leyyo.llm.openai.responses-only',
        'The built-in tools of OpenAI need the Responses API',
        {
          llm: this.name,
          hint: 'Web search, file search and computer use are tools of the Responses API; the Chat Completions API has none of them.',
          fix: "Add api: 'responses' to the options (LLM_OPENAI_API=responses), or leave webSearch, fileSearchStores and computerUse out.",
        },
      );
    }
    this._assertComputerUse(options);
    // Loaded on the first open: an application whose connections never open never loads it.
    return this.clientOf(options, await openaiLibrary.load());
  }

  /**
   * The audio of an `input_audio` part: its base64 data and its format. A server on the same
   * protocol that takes other data (an address, a data URL) gives it here.
   */
  protected inputAudioOf(audio: LlmAudioPart): { data: string; format: 'wav' | 'mp3' } {
    return { data: audio.data ?? '', format: AUDIO_FORMATS[audio.mediaType] ?? 'wav' };
  }

  /**
   * The client of the options: `.native(...)` with the options over it. `sdk` is the module of
   * `openai`, loaded when the connection opens.
   */
  protected clientOf(options: O, sdk: typeof OpenaiSdk): OpenAI {
    return new sdk.OpenAI(
      this.libraryOptionsOf<ClientOptions>(
        {
          apiKey: options.apiKey,
          baseURL: options.baseUrl,
          organization: options.organization,
          project: options.project,
          maxRetries: options.maxRetries,
        },
        this.defaultsOf(),
      ),
    );
  }

  /**
   * The options of the client that neither the options nor `.native(...)` give: `null`, so the
   * client reads no environment variable of its own; the address of the `preset`, when one is set. A driver on the same protocol gives its own
   * address here.
   */
  protected defaultsOf(): Partial<ClientOptions> {
    const { preset } = this.resolved();
    return {
      apiKey: null,
      adminAPIKey: null,
      baseURL: preset === undefined ? null : OPENAI_PRESET_URLS[preset],
      organization: null,
      project: null,
    };
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected async check(native: OpenAI, check: LlmCheck): Promise<void> {
    await native.models.list(this._requestOptionsOf(check));
  }

  protected async complete(native: OpenAI, prompt: LlmPrompt): Promise<LlmReply> {
    if (this.resolved().api === 'responses') {
      const response = await native.responses.create(
        this._responseParamsOf(prompt),
        this._requestOptionsOf(prompt),
      );
      return this._replyOfResponse(response, prompt.model);
    }
    const completion = await native.chat.completions.create(
      this.paramsOf(prompt),
      this._requestOptionsOf(prompt),
    );
    const choice = completion.choices[0];
    const content: LlmAssistantPart[] = [];
    const reasoning = this._reasoningTextOf(choice?.message);
    if (reasoning !== '') {
      content.push({ type: 'reasoning', text: reasoning });
    }
    const text = choice?.message.content ?? '';
    if (text !== '') {
      content.push({ type: 'text', text });
    }
    // A refusal (of structured output, mostly) comes instead of the content: its text is the
    // answer and it finishes as `content-filter`, like a refusal of the Responses API.
    const refusal = choice?.message.refusal ?? '';
    if (refusal !== '') {
      content.push({ type: 'text', text: refusal });
    }
    for (const call of choice?.message.tool_calls ?? []) {
      if (call.type === 'function') {
        content.push(this.toolCallOf(call.id, call.function.name, call.function.arguments));
      }
    }
    return {
      model: completion.model,
      content,
      finish: refusal === '' ? this._finishOf(choice?.finish_reason) : 'content-filter',
      usage: this._chatUsageOf(completion.usage),
    };
  }

  protected async *streamReply(native: OpenAI, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    if (this.resolved().api === 'responses') {
      yield* this._streamResponse(native, prompt);
      return;
    }
    const stream = await native.chat.completions.create(
      { ...this.paramsOf(prompt), stream: true, stream_options: { include_usage: true } },
      this._requestOptionsOf(prompt),
    );
    let model = prompt.model;
    let text = '';
    let reasoning = '';
    let refusal = '';
    let finish: string | null | undefined;
    let usage: LlmReply['usage'] = { inputTokens: 0, outputTokens: 0 };
    const calls: PendingCall[] = [];
    const slots = new Map<number, PendingCall>();
    for await (const chunk of stream) {
      // Every event resets the idle timer of the base, also one that brings no text.
      yield { type: 'text', text: '' };
      model = chunk.model === '' ? model : chunk.model;
      if (chunk.usage != null) {
        usage = this._chatUsageOf(chunk.usage);
      }
      const choice = chunk.choices[0];
      if (choice === undefined) {
        continue;
      }
      finish = choice.finish_reason ?? finish;
      const thought = this._reasoningTextOf(choice.delta);
      if (thought !== '') {
        reasoning += thought;
        yield { type: 'reasoning', text: thought };
      }
      const piece = choice.delta.content ?? '';
      if (piece !== '') {
        text += piece;
        yield { type: 'text', text: piece };
      }
      const refused = choice.delta.refusal ?? '';
      if (refused !== '') {
        refusal += refused;
        yield { type: 'text', text: refused };
      }
      for (const delta of choice.delta.tool_calls ?? []) {
        this._addDelta(calls, slots, delta);
      }
    }
    if (finish == null) {
      throw this.truncated();
    }
    const content: LlmAssistantPart[] = [
      ...(reasoning === '' ? [] : [{ type: 'reasoning', text: reasoning } as const]),
      ...(text === '' ? [] : [{ type: 'text', text } as const]),
      ...(refusal === '' ? [] : [{ type: 'text', text: refusal } as const]),
      ...calls.filter((c) => c.name !== '').map((c) => this.toolCallOf(c.id, c.name, c.arguments)),
    ];
    const finished = refusal === '' ? this._finishOf(finish) : 'content-filter';
    yield { type: 'reply', reply: { model, content, finish: finished, usage } };
  }

  protected async embedTexts(native: OpenAI, embedding: LlmEmbedding): Promise<LlmEmbedded> {
    const vectors: number[][] = [];
    let model = embedding.model;
    let inputTokens = 0;
    for (let start = 0; start < embedding.inputs.length; start += this.maxEmbedInputs) {
      const response = await native.embeddings.create(
        {
          model: embedding.model,
          input: embedding.inputs.slice(start, start + this.maxEmbedInputs),
          encoding_format: 'float',
          ...(embedding.dimensions === undefined ? {} : { dimensions: embedding.dimensions }),
        },
        this._requestOptionsOf(embedding),
      );
      model = response.model;
      inputTokens += response.usage.prompt_tokens;
      vectors.push(...[...response.data].sort((a, b) => a.index - b.index).map((d) => d.embedding));
    }
    return { model, vectors, inputTokens };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    // Not loaded yet: the error cannot be one of the library.
    const sdk = openaiLibrary.loaded;
    if (sdk === undefined) {
      return undefined;
    }
    if (e instanceof sdk.APIConnectionTimeoutError) {
      return LlmTimeoutError;
    }
    if (e instanceof sdk.APIConnectionError) {
      return LlmUnavailableError;
    }
    if (!(e instanceof sdk.APIError)) {
      return undefined;
    }
    const given: unknown = e.status;
    if (typeof given !== 'number') {
      // An error event of a stream has no status; its type (or code) tells what it is.
      const type: unknown = e.type;
      const code: unknown = e.code;
      return (
        (typeof type === 'string' ? ERROR_TYPES[type] : undefined) ??
        (typeof code === 'string' ? ERROR_TYPES[code] : undefined)
      );
    }
    const status = given;
    return this.statusClassOf(status);
  }

  /** The request of the Chat Completions API. */
  protected paramsOf(prompt: LlmPrompt): ChatCompletionCreateParamsNonStreaming {
    const system: ChatCompletionMessageParam[] =
      prompt.system === undefined ? [] : [{ role: 'system', content: prompt.system }];
    return {
      model: prompt.model,
      messages: [...system, ...prompt.messages.flatMap((m) => this._messagesOf(m))],
      ...(prompt.tools.length === 0
        ? {}
        : {
            tools: prompt.tools.map((t) => ({
              type: 'function',
              function: {
                name: t.name,
                description: t.description,
                parameters: t.parameters ?? { type: 'object', properties: {} },
              },
            })),
            tool_choice: this._toolChoiceOf(prompt),
          }),
      ...(prompt.maxTokens === undefined ? {} : this.tokenLimitOf(prompt.maxTokens)),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { top_p: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop: [...prompt.stop] }),
      ...(prompt.output === undefined ? {} : this.outputOf(prompt.output)),
      ...(prompt.reasoning === undefined ? {} : this.reasoningOf(prompt.reasoning)),
    };
  }

  /** How reasoning is asked for: `reasoning_effort`, `medium` when the request gives none. */
  protected reasoningOf(reasoning: LlmReasoning): Partial<ChatCompletionCreateParamsNonStreaming> {
    return { reasoning_effort: reasoning.effort ?? 'medium' };
  }

  /** How the limit of the answer is sent; compatible servers may take `max_tokens` only. */
  protected tokenLimitOf(maxTokens: number): Partial<ChatCompletionCreateParamsNonStreaming> {
    return { max_completion_tokens: maxTokens };
  }

  /**
   * How structured output is asked for: `strict` only for a schema strict mode takes (see
   * `isStrictSchema`), else OpenAI answers a strict request with 400.
   */
  protected outputOf(
    output: NonNullable<LlmPrompt['output']>,
  ): Partial<ChatCompletionCreateParamsNonStreaming> {
    return {
      response_format: {
        type: 'json_schema',
        json_schema: {
          name: output.name,
          schema: output.schema,
          strict: this.isStrictSchema(output.schema),
        },
      },
    };
  }

  /**
   * Whether OpenAI's strict mode takes a schema: every object in it lists all its properties in
   * `required` and has `additionalProperties: false`. A zod `.optional()` field is left out of
   * `required`, so such a schema goes without `strict` (`.nullable()` keeps a field required).
   */
  protected isStrictSchema(schema: LlmJsonSchema): boolean {
    const isNode = (v: unknown): v is Readonly<Record<string, unknown>> =>
      typeof v === 'object' && v !== null && !Array.isArray(v);
    const fits = (node: unknown): boolean => {
      if (Array.isArray(node)) {
        return node.every(fits);
      }
      if (!isNode(node)) {
        return true;
      }
      const properties = node['properties'];
      const type = node['type'];
      const isObject =
        type === 'object' || (Array.isArray(type) && type.includes('object')) || isNode(properties);
      if (isObject) {
        const keys = isNode(properties) ? Object.keys(properties) : [];
        const required = Array.isArray(node['required']) ? (node['required'] as unknown[]) : [];
        if (node['additionalProperties'] !== false || !keys.every((k) => required.includes(k))) {
          return false;
        }
      }
      return Object.entries(node).every(([key, value]) =>
        key === 'properties' || key === '$defs' || key === 'definitions'
          ? !isNode(value) || Object.values(value).every(fits)
          : key === 'items' || key === 'anyOf' || key === 'allOf' || key === 'prefixItems'
            ? fits(value)
            : true,
      );
    };
    return fits(schema);
  }

  /** The messages of the API for a message: a tool message is one message per result. */
  private _messagesOf(message: LlmPromptMessage): ChatCompletionMessageParam[] {
    switch (message.role) {
      case 'user':
        return [
          {
            role: 'user',
            content: message.content.map((p): ChatCompletionContentPart => {
              switch (p.type) {
                case 'text':
                  return { type: 'text', text: p.text };
                case 'image':
                  return { type: 'image_url', image_url: { url: this._imageUrlOf(p) } };
                case 'file':
                  return {
                    type: 'file',
                    file: { file_data: this._dataUrlOf(p), filename: p.name ?? 'document' },
                  };
                case 'audio':
                  return { type: 'input_audio', input_audio: this.inputAudioOf(p) };
              }
            }),
          },
        ];
      case 'assistant': {
        const text = message.content
          .filter((p) => p.type === 'text')
          .map((p) => p.text)
          .join('');
        const calls = message.content.filter((p) => p.type === 'tool-call');
        return [
          {
            role: 'assistant',
            content: text === '' ? null : text,
            ...(calls.length === 0
              ? {}
              : {
                  tool_calls: calls.map((c) => ({
                    id: c.id,
                    type: 'function',
                    function: { name: c.name, arguments: JSON.stringify(c.input) },
                  })),
                }),
          },
        ];
      }
      case 'tool':
        return message.content.map((r) => ({
          role: 'tool',
          tool_call_id: r.id,
          content: r.isError === true ? `Error: ${r.output}` : r.output,
        }));
    }
  }

  private _toolChoiceOf(prompt: LlmPrompt): ChatCompletionToolChoiceOption {
    const choice = prompt.toolChoice;
    return typeof choice === 'string'
      ? choice
      : { type: 'function', function: { name: choice.name } };
  }

  private _finishOf(reason: string | null | undefined): LlmFinish {
    return FINISHES[reason ?? 'stop'] ?? 'other';
  }

  /**
   * The options of a request: the signal, and the timeout of the call when one is on. The timeout
   * of the library ends at the headers (Node's fetch then bounds the body with its own 5 minute
   * timeouts); the signal stops the call at any time.
   */
  private _requestOptionsOf(call: { signal: AbortSignal; timeoutMs?: number }): {
    signal: AbortSignal;
    timeout?: number;
  } {
    return {
      signal: call.signal,
      ...(call.timeoutMs === undefined ? {} : { timeout: call.timeoutMs }),
    };
  }

  /**
   * Adds a streamed piece of a tool call. Pieces of one call share its `index`; a piece with
   * another `id` than the call at its index starts a new call (a server that numbers every call
   * 0). A server on the same protocol may send the whole name in every piece: a name the call
   * already has is not added again.
   */
  private _addDelta(
    calls: PendingCall[],
    slots: Map<number, PendingCall>,
    delta: { index: number; id?: string; function?: { name?: string; arguments?: string } },
  ): void {
    const id = delta.id ?? '';
    let call = slots.get(delta.index);
    if (call === undefined || (id !== '' && call.id !== '' && id !== call.id)) {
      call = { id: '', name: '', arguments: '' };
      calls.push(call);
      slots.set(delta.index, call);
    }
    call.id = id === '' ? call.id : id;
    const name = delta.function?.name ?? '';
    if (name !== call.name) {
      call.name += name;
    }
    call.arguments += delta.function?.arguments ?? '';
  }

  /** The address of an image: its URL, or its data as a data URL. */
  private _imageUrlOf(image: LlmImagePart): string {
    return image.url ?? `data:${image.mediaType};base64,${image.data}`;
  }

  /** The data of an inline file as a data URL. */
  private _dataUrlOf(file: LlmFilePart): string {
    return `data:${file.mediaType};base64,${file.data ?? ''}`;
  }

  /** The reasoning text a compatible server adds to a message or a delta; `''` without one. */
  private _reasoningTextOf(given: object | undefined): string {
    const { reasoning_content: content, reasoning } = (given ?? {}) as ReasoningText;
    return typeof content === 'string' ? content : typeof reasoning === 'string' ? reasoning : '';
  }

  /** The usage of the Chat Completions API, with the cached and the reasoning tokens. */
  private _chatUsageOf(usage: ChatUsage | null | undefined): LlmReply['usage'] {
    return {
      inputTokens: usage?.prompt_tokens ?? 0,
      outputTokens: usage?.completion_tokens ?? 0,
      cachedInputTokens: usage?.prompt_tokens_details?.cached_tokens ?? 0,
      reasoningTokens: usage?.completion_tokens_details?.reasoning_tokens ?? 0,
    };
  }

  /**
   * The request of the Responses API.
   * @throws {DeveloperError} `leyyo.llm.openai.no-stop` with stop sequences, which it has not.
   */
  private _responseParamsOf(prompt: LlmPrompt): ResponseCreateParamsNonStreaming {
    if (prompt.stop.length > 0) {
      throw new DeveloperError(
        'leyyo.llm.openai.no-stop',
        'The Responses API of OpenAI has no stop sequences',
        {
          llm: this.name,
          hint: 'The Responses API ends an answer only where the model does; stop sequences are a field of the Chat Completions API.',
          fix: "Leave stop out of the request, or run the connection on api: 'chat-completions'.",
        },
      );
    }
    const options = this.resolved();
    const tools: ResponsesTool[] = prompt.tools.map((t) => ({
      type: 'function',
      name: t.name,
      description: t.description,
      parameters: { ...(t.parameters ?? { type: 'object', properties: {} }) },
      strict: false,
    }));
    if (options.webSearch === true) {
      tools.push({ type: 'web_search' });
    }
    const stores = options.fileSearchStores ?? [];
    if (stores.length > 0) {
      tools.push({ type: 'file_search', vector_store_ids: [...stores] });
    }
    const computer = options.computerUse;
    if (computer !== undefined) {
      if (prompt.tools.some((t) => t.name === openaiComputer.toolName)) {
        throw new DeveloperError(
          'leyyo.llm.openai.computer-tool-name',
          'A tool has the name of the computer tool',
          {
            llm: this.name,
            tool: openaiComputer.toolName,
            hint: 'With computerUse the calls of the computer come back as tool calls of that name, so a function tool of the same name could not be told apart.',
            fix: 'Rename the function tool.',
          },
        );
      }
      tools.push({
        type: 'computer_use_preview',
        display_width: computer.displayWidth,
        display_height: computer.displayHeight,
        environment: computer.environment,
      });
    }
    const choice = prompt.toolChoice;
    const toolChoice: ToolChoiceOptions | ToolChoiceFunction =
      typeof choice === 'string' ? choice : { type: 'function', name: choice.name };
    return {
      model: prompt.model,
      input: prompt.messages.flatMap((m) => this._itemsOf(m)),
      ...(prompt.system === undefined ? {} : { instructions: prompt.system }),
      ...(tools.length === 0 ? {} : { tools, tool_choice: toolChoice }),
      ...(prompt.maxTokens === undefined ? {} : { max_output_tokens: prompt.maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { top_p: prompt.topP }),
      ...(prompt.output === undefined
        ? {}
        : {
            text: {
              format: {
                type: 'json_schema',
                name: prompt.output.name,
                schema: { ...prompt.output.schema },
                strict: this.isStrictSchema(prompt.output.schema),
              },
            },
          }),
      ...(prompt.reasoning === undefined
        ? {}
        : { reasoning: { effort: prompt.reasoning.effort ?? 'medium', summary: 'auto' } }),
    };
  }

  /** The input items of the Responses API for a message; the reasoning of the model stays out. */
  private _itemsOf(message: LlmPromptMessage): ResponseInputItem[] {
    switch (message.role) {
      case 'user':
        return [
          {
            role: 'user',
            content: message.content.flatMap((p): ResponseInputContent[] => {
              switch (p.type) {
                case 'text':
                  return [{ type: 'input_text', text: p.text }];
                case 'image':
                  return [{ type: 'input_image', image_url: this._imageUrlOf(p), detail: 'auto' }];
                case 'file':
                  return [
                    p.url === undefined
                      ? {
                          type: 'input_file',
                          file_data: this._dataUrlOf(p),
                          filename: p.name ?? 'document',
                        }
                      : { type: 'input_file', file_url: p.url },
                  ];
                case 'audio':
                  // Never here: audioTypes is empty on the Responses API, so the base refuses it.
                  return [];
              }
            }),
          },
        ];
      case 'assistant': {
        const items: ResponseInputItem[] = [];
        if (this.resolved().computerUse !== undefined) {
          // A computer call needs the reasoning item before it; it goes back by its id.
          for (const part of message.content) {
            if (part.type === 'reasoning' && part.signature?.startsWith('rs_') === true) {
              items.push({
                type: 'reasoning',
                id: part.signature,
                summary: part.text === '' ? [] : [{ type: 'summary_text', text: part.text }],
              });
            }
          }
        }
        const text = message.content
          .filter((p) => p.type === 'text')
          .map((p) => p.text)
          .join('');
        if (text !== '') {
          items.push({ role: 'assistant', content: text });
        }
        for (const call of message.content.filter((p) => p.type === 'tool-call')) {
          const computer = this._computerCallOf(call);
          if (computer !== undefined) {
            items.push(computer);
            continue;
          }
          items.push({
            type: 'function_call',
            call_id: call.id,
            name: call.name,
            arguments: JSON.stringify(call.input),
          });
        }
        return items;
      }
      case 'tool':
        return message.content.map((r): ResponseInputItem =>
          this._isComputerResult(r)
            ? this._computerOutputOf(r)
            : {
                type: 'function_call_output',
                call_id: r.id,
                output: r.isError === true ? `Error: ${r.output}` : r.output,
              },
        );
    }
  }

  /**
   * @throws {DeveloperError} `leyyo.llm.openai.invalid-computer-use` for a display without a
   * positive size or an unknown environment.
   */
  private _assertComputerUse(options: O): void {
    const computer = options.computerUse;
    if (computer === undefined) {
      return;
    }
    const isSize = (v: unknown): boolean => Number.isInteger(v) && (v as number) > 0;
    if (
      !isSize(computer.displayWidth) ||
      !isSize(computer.displayHeight) ||
      !(OpenaiComputerEnvironmentItems as readonly unknown[]).includes(computer.environment)
    ) {
      throw new DeveloperError(
        'leyyo.llm.openai.invalid-computer-use',
        'The computer use options are not valid',
        {
          llm: this.name,
          hint: 'computerUse gives the model the size of the display in whole pixels and the kind of computer.',
          fix: `Give computerUse: { displayWidth: 1280, displayHeight: 800, environment: 'browser' }; the environments are ${OpenaiComputerEnvironmentItems.join(', ')}.`,
        },
      );
    }
  }

  /** The `computer_call` item of a tool call of the computer; `undefined` for another call. */
  private _computerCallOf(call: LlmToolCallPart): ResponseInputItem | undefined {
    if (this.resolved().computerUse === undefined) {
      return undefined;
    }
    const computer = openaiComputer.callOf(call);
    if (computer === undefined) {
      return undefined;
    }
    const actions = computer.actions.map((a) => this._wireActionOf(a));
    const [first] = actions;
    return {
      type: 'computer_call',
      id: computer.itemId,
      call_id: call.id,
      ...(actions.length === 1 && first !== undefined ? { action: first } : { actions }),
      pending_safety_checks: computer.safetyChecks.map((c) => ({ ...c })),
      status: 'completed',
    };
  }

  /** Whether a tool result answers a computer call. */
  private _isComputerResult(result: LlmToolResultPart): boolean {
    return this.resolved().computerUse !== undefined && result.name === openaiComputer.toolName;
  }

  /**
   * The `computer_call_output` item of a computer call's result.
   * @throws {DeveloperError} `leyyo.llm.openai.computer-output` for an output that is not the JSON
   * of `openaiComputer.resultOf(...)`.
   */
  private _computerOutputOf(result: LlmToolResultPart): ResponseInputItem {
    let output: Partial<OpenaiComputerOutput> = {};
    try {
      output = JSON.parse(result.output) as Partial<OpenaiComputerOutput>;
    } catch {
      // Not JSON: refused below.
    }
    if (typeof output.screenshot !== 'string' || output.screenshot === '') {
      throw new DeveloperError(
        'leyyo.llm.openai.computer-output',
        'The result of a computer call has no screenshot',
        {
          llm: this.name,
          call: result.id,
          hint: 'OpenAI takes the screenshot after the actions as the output of a computer call.',
          fix: 'Make the result with openaiComputer.resultOf(call, { type: "image", mediaType: "image/png", data }).',
        },
      );
    }
    const acknowledged = output.acknowledgedSafetyChecks ?? [];
    return {
      type: 'computer_call_output',
      call_id: result.id,
      output: { type: 'computer_screenshot', image_url: output.screenshot },
      ...(acknowledged.length === 0
        ? {}
        : { acknowledged_safety_checks: acknowledged.map((c) => ({ ...c })) }),
    };
  }

  /** The tool call part of a computer call of an answer. */
  private _computerPartOf(item: ResponseComputerToolCall): LlmToolCallPart {
    const wire = item.actions ?? (item.action === undefined ? [] : [item.action]);
    const input: OpenaiComputerCall = {
      actions: wire.map((a) => this._actionOf(a)),
      safetyChecks: item.pending_safety_checks.map((c): OpenaiSafetyCheck => ({
        id: c.id,
        ...(c.code == null ? {} : { code: c.code }),
        ...(c.message == null ? {} : { message: c.message }),
      })),
      itemId: item.id,
    };
    return {
      type: 'tool-call',
      id: item.call_id,
      name: openaiComputer.toolName,
      input: input as unknown as Readonly<Record<string, unknown>>,
    };
  }

  /** An action of the Responses API as the driver gives it. */
  private _actionOf(action: WireAction): OpenaiComputerAction {
    const keys = (given: readonly string[] | null | undefined): { keys?: readonly string[] } =>
      given == null ? {} : { keys: [...given] };
    switch (action.type) {
      case 'click':
        return {
          type: 'click',
          x: action.x,
          y: action.y,
          button: action.button,
          ...keys(action.keys),
        };
      case 'double_click':
        return { type: 'double-click', x: action.x, y: action.y, ...keys(action.keys) };
      case 'drag':
        return {
          type: 'drag',
          path: action.path.map((p) => ({ x: p.x, y: p.y })),
          ...keys(action.keys),
        };
      case 'keypress':
        return { type: 'keypress', keys: [...action.keys] };
      case 'move':
        return { type: 'move', x: action.x, y: action.y, ...keys(action.keys) };
      case 'screenshot':
        return { type: 'screenshot' };
      case 'scroll':
        return {
          type: 'scroll',
          x: action.x,
          y: action.y,
          scrollX: action.scroll_x,
          scrollY: action.scroll_y,
          ...keys(action.keys),
        };
      case 'type':
        return { type: 'type', text: action.text };
      case 'wait':
        return { type: 'wait' };
    }
  }

  /** An action as the Responses API takes it back. */
  private _wireActionOf(action: OpenaiComputerAction): WireAction {
    const keys = (given: readonly string[] | undefined): { keys?: string[] } =>
      given === undefined ? {} : { keys: [...given] };
    switch (action.type) {
      case 'click':
        return {
          type: 'click',
          x: action.x,
          y: action.y,
          button: action.button,
          ...keys(action.keys),
        };
      case 'double-click':
        return { type: 'double_click', x: action.x, y: action.y, keys: [...(action.keys ?? [])] };
      case 'drag':
        return {
          type: 'drag',
          path: action.path.map((p) => ({ x: p.x, y: p.y })),
          ...keys(action.keys),
        };
      case 'keypress':
        return { type: 'keypress', keys: [...action.keys] };
      case 'move':
        return { type: 'move', x: action.x, y: action.y, ...keys(action.keys) };
      case 'screenshot':
        return { type: 'screenshot' };
      case 'scroll':
        return {
          type: 'scroll',
          x: action.x,
          y: action.y,
          scroll_x: action.scrollX,
          scroll_y: action.scrollY,
          ...keys(action.keys),
        };
      case 'type':
        return { type: 'type', text: action.text };
      case 'wait':
        return { type: 'wait' };
    }
  }

  /** The reply of a response of the Responses API. */
  private _replyOfResponse(response: Response, model: string): LlmReply {
    const content: LlmAssistantPart[] = [];
    const isComputer = this.resolved().computerUse !== undefined;
    let isRefused = false;
    for (const item of response.output) {
      if (item.type === 'reasoning') {
        const text = item.summary.map((s) => s.text).join('\n\n');
        if (isComputer) {
          // Kept with its id, even without a summary: a computer call goes back after it.
          content.push({ type: 'reasoning', text, signature: item.id });
        } else if (text !== '') {
          content.push({ type: 'reasoning', text });
        }
      } else if (item.type === 'message') {
        for (const part of item.content) {
          const text = part.type === 'output_text' ? part.text : part.refusal;
          isRefused ||= part.type === 'refusal';
          if (text !== '') {
            content.push({ type: 'text', text });
          }
        }
      } else if (item.type === 'function_call') {
        content.push(this.toolCallOf(item.call_id, item.name, item.arguments));
      } else if (item.type === 'computer_call') {
        content.push(this._computerPartOf(item));
      }
    }
    const usage = response.usage;
    return {
      model: response.model === '' ? model : response.model,
      content,
      finish: this._responseFinishOf(response, content, isRefused),
      usage: {
        inputTokens: usage?.input_tokens ?? 0,
        outputTokens: usage?.output_tokens ?? 0,
        cachedInputTokens: usage?.input_tokens_details.cached_tokens ?? 0,
        reasoningTokens: usage?.output_tokens_details.reasoning_tokens ?? 0,
      },
    };
  }

  /** Why a response of the Responses API stopped. */
  private _responseFinishOf(
    response: Response,
    content: readonly LlmAssistantPart[],
    isRefused: boolean,
  ): LlmFinish {
    if (response.status === 'incomplete') {
      const reason = response.incomplete_details?.reason;
      return reason === 'max_output_tokens'
        ? 'length'
        : reason === 'content_filter'
          ? 'content-filter'
          : 'other';
    }
    if (isRefused) {
      return 'content-filter';
    }
    if (response.status !== 'completed') {
      return 'other';
    }
    return content.some((p) => p.type === 'tool-call') ? 'tool-calls' : 'stop';
  }

  /**
   * A streamed response of the Responses API: the reasoning summary and the text as they come,
   * the reply of the whole response at its end.
   * @yields {LlmDelta} The reasoning and the text as they come, then the reply.
   * @throws {LlmProviderError} when the response failed, or the class of its error code
   * (`rate_limit_exceeded` is `LlmQuotaError`, `server_error` `LlmUnavailableError`, ...).
   */
  private async *_streamResponse(native: OpenAI, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await native.responses.create(
      { ...this._responseParamsOf(prompt), stream: true },
      this._requestOptionsOf(prompt),
    );
    let isFinished = false;
    // The other events (items added, parts done, tool calls in progress) add no text.
    for await (const event of stream) {
      // Every event resets the idle timer of the base, also one that brings no text.
      yield { type: 'text', text: '' };
      if (event.type === 'response.reasoning_summary_text.delta') {
        yield { type: 'reasoning', text: event.delta };
      } else if (
        event.type === 'response.output_text.delta' ||
        event.type === 'response.refusal.delta'
      ) {
        yield { type: 'text', text: event.delta };
      } else if (event.type === 'response.completed' || event.type === 'response.incomplete') {
        isFinished = true;
        yield { type: 'reply', reply: this._replyOfResponse(event.response, prompt.model) };
      } else if (event.type === 'response.failed') {
        const code = event.response.error?.code ?? 'failed';
        const Failed = ERROR_TYPES[code] ?? LlmProviderError;
        throw new Failed({ llm: this.name, op: 'stream', reason: code });
      }
    }
    if (!isFinished) {
      throw this.truncated();
    }
  }
}
