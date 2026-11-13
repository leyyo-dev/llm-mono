import OpenAI, { APIConnectionError, APIError, type ClientOptions } from 'openai';
import type {
  ChatCompletionContentPart,
  ChatCompletionCreateParamsNonStreaming,
  ChatCompletionMessageParam,
  ChatCompletionToolChoiceOption,
} from 'openai/resources/chat/completions';
import type {
  Response,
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
  LlmUnavailableError,
  type LlmAssistantPart,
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
  type LlmSettings,
  type LlmToolCallPart,
} from '@leyyo/llm';

import { LlmOpenaiConfig, type LlmOpenaiOptions } from './config/openai.config.ts';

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
 * Images go by URL or inline, PDFs inline (`file_data`; by URL on the Responses API). `reasoning`
 * is `reasoning_effort` (Responses: `reasoning.effort` with an `auto` summary); compatible
 * servers that give their reasoning text (`reasoning_content`, `reasoning`) have it in the
 * answer. Prompt caching is OpenAI's own, on every prompt: `promptCache` changes nothing, and
 * the cached and reasoning tokens come in the usage. `maxRetries` is the client's.
 */
export class LlmOpenai<O extends LlmOpenaiOptions = LlmOpenaiOptions> extends LlmBase<OpenAI, O> {
  /** The most texts one request of the provider embeds; longer lists are sent in parts. */
  protected readonly maxEmbedInputs: number = 2048;

  /**
   *
   */
  override get hasImageUrls(): boolean {
    return true;
  }

  /**
   *
   */
  override get fileTypes(): readonly string[] {
    return ['application/pdf'];
  }

  /**
   *
   */
  override get hasFileUrls(): boolean {
    return this.resolved().api === 'responses';
  }

  /**
   *
   */
  override get hasReasoning(): boolean {
    return true;
  }

  /**
   *
   */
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
   * @throws {DeveloperError} `leyyo.llm.openai.responses-only` with a built-in tool on the Chat
   * Completions API.
   */
  protected open(): Promise<OpenAI> {
    const options = this.resolved();
    const hasBuiltIns = options.webSearch === true || (options.fileSearchStores ?? []).length > 0;
    if (hasBuiltIns && options.api !== 'responses') {
      throw new DeveloperError(
        'leyyo.llm.openai.responses-only',
        'The built-in tools of OpenAI need the Responses API',
        {
          llm: this.name,
          hint: 'Web search and file search are tools of the Responses API; the Chat Completions API has none of them.',
          fix: "Add api: 'responses' to the options (LLM_OPENAI_API=responses), or leave webSearch and fileSearchStores out.",
        },
      );
    }
    return Promise.resolve(this.clientOf(options));
  }

  /** The client of the options: `.native(...)` with the options over it. */
  protected clientOf(options: O): OpenAI {
    return new OpenAI(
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
   * client reads no environment variable of its own. A driver on the same protocol gives its own
   * address here.
   */
  protected defaultsOf(): Partial<ClientOptions> {
    return { apiKey: null, adminAPIKey: null, baseURL: null, organization: null, project: null };
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected async check(native: OpenAI): Promise<void> {
    await native.models.list();
  }

  protected async complete(native: OpenAI, prompt: LlmPrompt): Promise<LlmReply> {
    if (this.resolved().api === 'responses') {
      const response = await native.responses.create(this._responseParamsOf(prompt), {
        signal: prompt.signal,
      });
      return this._replyOfResponse(response, prompt.model);
    }
    const completion = await native.chat.completions.create(this.paramsOf(prompt), {
      signal: prompt.signal,
    });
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
    for (const call of choice?.message.tool_calls ?? []) {
      if (call.type === 'function') {
        content.push(this.callOf(call.id, call.function.name, call.function.arguments));
      }
    }
    return {
      model: completion.model,
      content,
      finish: this._finishOf(choice?.finish_reason),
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
      { signal: prompt.signal },
    );
    let model = prompt.model;
    let text = '';
    let reasoning = '';
    let finish: string | null | undefined;
    let usage: LlmReply['usage'] = { inputTokens: 0, outputTokens: 0 };
    const calls: PendingCall[] = [];
    for await (const chunk of stream) {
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
      for (const delta of choice.delta.tool_calls ?? []) {
        const call = (calls[delta.index] ??= { id: '', name: '', arguments: '' });
        call.id = delta.id ?? call.id;
        call.name += delta.function?.name ?? '';
        call.arguments += delta.function?.arguments ?? '';
      }
    }
    const content: LlmAssistantPart[] = [
      ...(reasoning === '' ? [] : [{ type: 'reasoning', text: reasoning } as const]),
      ...(text === '' ? [] : [{ type: 'text', text } as const]),
      ...calls.filter((c) => c.name !== '').map((c) => this.callOf(c.id, c.name, c.arguments)),
    ];
    yield { type: 'reply', reply: { model, content, finish: this._finishOf(finish), usage } };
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
        { signal: embedding.signal },
      );
      model = response.model;
      inputTokens += response.usage.prompt_tokens;
      vectors.push(...[...response.data].sort((a, b) => a.index - b.index).map((d) => d.embedding));
    }
    return { model, vectors, inputTokens };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (e instanceof APIConnectionError) {
      return LlmUnavailableError;
    }
    if (!(e instanceof APIError)) {
      return undefined;
    }
    const given: unknown = e.status;
    const status = typeof given === 'number' ? given : 0;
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

  /** How structured output is asked for. */
  protected outputOf(
    output: NonNullable<LlmPrompt['output']>,
  ): Partial<ChatCompletionCreateParamsNonStreaming> {
    return {
      response_format: {
        type: 'json_schema',
        json_schema: { name: output.name, schema: output.schema, strict: true },
      },
    };
  }

  /** A tool call of the answer, its arguments parsed. */
  protected callOf(id: string, name: string, args: string): LlmToolCallPart {
    let input: Record<string, unknown> = {};
    try {
      const parsed: unknown = JSON.parse(args === '' ? '{}' : args);
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
        input = parsed as Record<string, unknown>;
      }
    } catch {
      // Arguments that are not JSON stay an empty object; the tool's own checks report it.
    }
    return { type: 'tool-call', id, name, input };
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
                strict: true,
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
            content: message.content.map((p): ResponseInputContent => {
              switch (p.type) {
                case 'text':
                  return { type: 'input_text', text: p.text };
                case 'image':
                  return { type: 'input_image', image_url: this._imageUrlOf(p), detail: 'auto' };
                case 'file':
                  return p.url === undefined
                    ? {
                        type: 'input_file',
                        file_data: this._dataUrlOf(p),
                        filename: p.name ?? 'document',
                      }
                    : { type: 'input_file', file_url: p.url };
              }
            }),
          },
        ];
      case 'assistant': {
        const items: ResponseInputItem[] = [];
        const text = message.content
          .filter((p) => p.type === 'text')
          .map((p) => p.text)
          .join('');
        if (text !== '') {
          items.push({ role: 'assistant', content: text });
        }
        for (const call of message.content.filter((p) => p.type === 'tool-call')) {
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
        return message.content.map((r) => ({
          type: 'function_call_output',
          call_id: r.id,
          output: r.isError === true ? `Error: ${r.output}` : r.output,
        }));
    }
  }

  /** The reply of a response of the Responses API. */
  private _replyOfResponse(response: Response, model: string): LlmReply {
    const content: LlmAssistantPart[] = [];
    let isRefused = false;
    for (const item of response.output) {
      if (item.type === 'reasoning') {
        const text = item.summary.map((s) => s.text).join('\n\n');
        if (text !== '') {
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
        content.push(this.callOf(item.call_id, item.name, item.arguments));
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
   * @throws {LlmProviderError} when the response failed.
   */
  private async *_streamResponse(native: OpenAI, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await native.responses.create(
      { ...this._responseParamsOf(prompt), stream: true },
      { signal: prompt.signal },
    );
    // The other events (items added, parts done, tool calls in progress) add nothing.
    for await (const event of stream) {
      if (event.type === 'response.reasoning_summary_text.delta') {
        yield { type: 'reasoning', text: event.delta };
      } else if (event.type === 'response.output_text.delta') {
        yield { type: 'text', text: event.delta };
      } else if (event.type === 'response.completed' || event.type === 'response.incomplete') {
        yield { type: 'reply', reply: this._replyOfResponse(event.response, prompt.model) };
      } else if (event.type === 'response.failed') {
        throw new LlmProviderError({
          llm: this.name,
          op: 'stream',
          reason: event.response.error?.code ?? 'failed',
        });
      }
    }
  }
}
