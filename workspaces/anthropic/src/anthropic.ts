import type { HookSet } from '@leyyo/core';
import type { Anthropic, ClientOptions } from '@anthropic-ai/sdk';
import type {
  ContentBlock,
  ContentBlockParam,
  DocumentBlockParam,
  MessageCreateParamsNonStreaming,
  MessageParam,
  OutputConfig,
  ThinkingConfigParam,
  Tool,
  ToolChoice,
} from '@anthropic-ai/sdk/resources/messages';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmQuotaError,
  LlmRequestError,
  LlmSetup,
  LlmTimeoutError,
  LlmUnavailableError,
  type LlmAssistantPart,
  type LlmCheck,
  type LlmDelta,
  type LlmEmbedded,
  type LlmErrorClass,
  type LlmFilePart,
  type LlmFinish,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmHook,
  type LlmSettings,
  type LlmTransport,
} from '@leyyo/llm';
import { anthropicLibrary } from './anthropic-library.ts';
import { LlmAnthropicConfig, type LlmAnthropicOptions } from './config/anthropic.config.ts';

/**
 * The error classes of an API error without a status (an error event in a stream), by its type.
 */
const ERROR_TYPES: Readonly<Record<string, LlmErrorClass>> = {
  overloaded_error: LlmUnavailableError,
  api_error: LlmUnavailableError,
  rate_limit_error: LlmQuotaError,
  timeout_error: LlmTimeoutError,
  authentication_error: LlmAuthenticationError,
  permission_error: LlmAuthenticationError,
  invalid_request_error: LlmRequestError,
  not_found_error: LlmRequestError,
  request_too_large: LlmRequestError,
};

/** The most tokens of an answer when neither the call nor the options give `maxTokens`. */
const DEFAULT_MAX_TOKENS = 4096;

/** The media types of the images Anthropic takes. */
type ImageMediaType = 'image/jpeg' | 'image/png' | 'image/gif' | 'image/webp';

const FINISHES: Readonly<Record<string, LlmFinish>> = {
  end_turn: 'stop',
  stop_sequence: 'stop',
  max_tokens: 'length',
  model_context_window_exceeded: 'length',
  tool_use: 'tool-calls',
  refusal: 'content-filter',
};

/** The marker of the end of a cached prefix. */
const CACHED = { cache_control: { type: 'ephemeral' } } as const;

/**
 * The tokens Anthropic counts: as input the uncached ones and those written to or read from the
 * cache; as output those of the answer, the thinking among them.
 */
interface GivenUsage {
  readonly input_tokens?: number | null;
  readonly cache_creation_input_tokens?: number | null;
  readonly cache_read_input_tokens?: number | null;
  readonly output_tokens?: number | null;
  readonly output_tokens_details?: { readonly thinking_tokens?: number | null } | null;
}

/** A block of the answer while it streams in, by its index. */
interface PendingBlock {
  type: 'text' | 'tool-call' | 'thinking' | 'redacted' | 'other';
  text: string;
  id: string;
  name: string;
  json: string;
  signature: string;
}

/**
 * The setup of `LlmAnthropic`: `.configure(...)`, `.native(...)` with the options of the
 * `Anthropic` client (`authToken`, `maxRetries`, `fetch`, `defaultHeaders`, ...; the API key and
 * the address of the options win), `.attach()`.
 */
export class LlmAnthropicSetup extends LlmSetup<
  LlmAnthropic,
  LlmAnthropicOptions,
  LlmAnthropicOptions,
  ClientOptions
> {}

/**
 * A model of Anthropic (Claude): `LlmAnthropic.create().configure(LLM_ANTHROPIC_CONFIG).attach()`
 * reads `LLM_ANTHROPIC_*`, `.configure({ apiKey, model: 'claude-haiku-5-5' })` takes the options.
 * It runs on the Messages API. The client never reads an environment variable itself: what the
 * options and `.native(...)` leave out is `null` for it.
 *
 * Differences from the other drivers:
 * - Anthropic makes no embeddings: `hasEmbeddings` is `false`, `embed` refuses.
 * - The API needs a limit of the answer: `maxTokens` is 4096 when neither the call nor the
 *   options give one.
 * - Tool results go back as a `user` message of `tool_result` blocks; neighbouring messages of
 *   the same role are joined into one.
 * - Structured output uses `output_config.format` (`json_schema`); the output name is not sent.
 * - A `temperature` above 1 is refused by the API (`LlmRequestError`).
 * - Images and PDFs go inline or by URL, `text/plain` files inline (as text documents, the name
 *   as their title). No audio: the Messages API has no audio input.
 * - `reasoning` is extended thinking: a `budgetTokens` (or an effort's budget given as
 *   `budgetTokens`) is `thinking: { type: 'enabled', budget_tokens }`, an effort is adaptive
 *   thinking with `output_config.effort`; the thinking comes back summarized, signed, as
 *   reasoning parts, and goes back with the next chat (redacted thinking as its data). Without
 *   `maxTokens` a budget gets 4096 tokens of answer on top. Thinking refuses a forced tool and a
 *   changed temperature (`LlmRequestError`).
 * - `promptCache` marks the system prompt, the last tool and the message before the last with
 *   `cache_control` (ephemeral, 5 minutes).
 * - The input tokens include the tokens written to (`cacheWriteTokens`) and read from
 *   (`cachedInputTokens`) the prompt cache.
 */
export class LlmAnthropic extends LlmBase<Anthropic, LlmAnthropicOptions> {
  override readonly hasEmbeddings: boolean = false;

  /** @inheritDoc */
  override get hasImageUrls(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get fileTypes(): readonly string[] {
    return ['application/pdf', 'text/plain'];
  }

  /** @inheritDoc */
  override get hasFileUrls(): boolean {
    return true;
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
    settings: LlmSettings<LlmAnthropicOptions, LlmAnthropicOptions>,
    library: ClientOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('anthropic', name, settings, library, hooks);
  }

  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: LlmAnthropicOptions): readonly LlmTransport[] {
    const address = options.baseUrl ?? this.nativeOption('baseURL');
    return typeof address === 'string' ? [{ address }] : [];
  }

  /** The setup of an Anthropic model. */
  static create(name?: string): LlmAnthropicSetup {
    return new LlmAnthropicSetup(
      name,
      (settings, n, library, hooks) => new LlmAnthropic(n, settings, library, hooks),
      LlmAnthropicConfig,
      'LlmAnthropic',
    );
  }

  protected async open(): Promise<Anthropic> {
    const { apiKey, baseUrl, maxRetries } = this.resolved();
    const library = this.libraryOptionsOf<ClientOptions>(
      { apiKey, baseURL: baseUrl, maxRetries },
      { baseURL: null },
    );
    // `null` keeps the client from reading ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN; it takes
    // one credential, so the one `.native(...)` did not give stays out.
    // Loaded on the first open: an application whose connections never open never loads it.
    const sdk = await anthropicLibrary.load();
    return new sdk.Anthropic({
      ...library,
      apiKey: library.apiKey ?? null,
      authToken: library.apiKey == null ? (library.authToken ?? null) : null,
    });
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected async check(native: Anthropic, check: LlmCheck): Promise<void> {
    await native.models.list({ limit: 1 }, this._requestOptionsOf(check));
  }

  protected async complete(native: Anthropic, prompt: LlmPrompt): Promise<LlmReply> {
    // An explicit timeout also keeps the SDK from refusing a large maxTokens without streaming.
    const message = await native.messages.create(
      this._paramsOf(prompt),
      this._requestOptionsOf(prompt),
    );
    return {
      model: message.model,
      content: this._contentOf(message.content),
      finish: this._finishOf(message.stop_reason),
      usage: this._usageOf(message.usage),
    };
  }

  protected async *streamReply(native: Anthropic, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await native.messages.create(
      { ...this._paramsOf(prompt), stream: true },
      this._requestOptionsOf(prompt),
    );
    let model = prompt.model;
    let finish: string | null = null;
    let isStopped = false;
    let given: GivenUsage = {};
    const blocks: (PendingBlock | undefined)[] = [];
    for await (const event of stream) {
      // Every event the SDK gives resets the idle timer of the base, also one that brings no text;
      // it drops the `ping` events of the API, so a phase of pings only counts as idle.
      yield { type: 'text', text: '' };
      switch (event.type) {
        case 'message_start':
          model = event.message.model;
          given = event.message.usage;
          break;
        case 'message_delta':
          finish = event.delta.stop_reason ?? finish;
          given = this._mergedUsageOf(given, event.usage);
          break;
        case 'content_block_start': {
          const block = event.content_block;
          const pending: PendingBlock = {
            type: 'other',
            text: '',
            id: '',
            name: '',
            json: '',
            signature: '',
          };
          if (block.type === 'thinking') {
            pending.type = 'thinking';
            pending.text = block.thinking;
            pending.signature = block.signature;
            if (block.thinking !== '') {
              yield { type: 'reasoning', text: block.thinking };
            }
          } else if (block.type === 'redacted_thinking') {
            pending.type = 'redacted';
            pending.json = block.data;
          } else if (block.type === 'text') {
            pending.type = 'text';
            pending.text = block.text;
            if (block.text !== '') {
              yield { type: 'text', text: block.text };
            }
          } else if (block.type === 'tool_use') {
            pending.type = 'tool-call';
            pending.id = block.id;
            pending.name = block.name;
          }
          blocks[event.index] = pending;
          break;
        }
        case 'content_block_delta': {
          const pending = blocks[event.index];
          if (pending === undefined) {
            break;
          }
          if (event.delta.type === 'text_delta' && pending.type === 'text') {
            pending.text += event.delta.text;
            if (event.delta.text !== '') {
              yield { type: 'text', text: event.delta.text };
            }
          } else if (event.delta.type === 'input_json_delta' && pending.type === 'tool-call') {
            pending.json += event.delta.partial_json;
          } else if (event.delta.type === 'thinking_delta' && pending.type === 'thinking') {
            pending.text += event.delta.thinking;
            if (event.delta.thinking !== '') {
              yield { type: 'reasoning', text: event.delta.thinking };
            }
          } else if (event.delta.type === 'signature_delta' && pending.type === 'thinking') {
            pending.signature += event.delta.signature;
          }
          break;
        }
        case 'message_stop':
          isStopped = true;
          break;
        case 'content_block_stop':
          break;
      }
    }
    // The stop reason (message_delta) or message_stop ends an answer; a body closed before both
    // is a cut answer.
    if (!isStopped && finish === null) {
      throw this.truncated();
    }
    const content: LlmAssistantPart[] = [];
    for (const block of blocks) {
      if (block?.type === 'thinking') {
        content.push({ type: 'reasoning', text: block.text, signature: block.signature });
      } else if (block?.type === 'redacted') {
        content.push({ type: 'reasoning', text: '', data: block.json });
      } else if (block?.type === 'text' && block.text !== '') {
        content.push({ type: 'text', text: block.text });
      } else if (block?.type === 'tool-call') {
        content.push(this.toolCallOf(block.id, block.name, block.json));
      }
    }
    yield {
      type: 'reply',
      reply: { model, content, finish: this._finishOf(finish), usage: this._usageOf(given) },
    };
  }

  protected embedTexts(): Promise<LlmEmbedded> {
    return Promise.reject(this.noEmbeddings());
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    // Not loaded yet: the error cannot be one of the library.
    const sdk = anthropicLibrary.loaded;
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
    // The SDK types the status of a caught APIError as any.
    const given: unknown = e.status;
    if (typeof given !== 'number') {
      // An error event of a stream has no status; its type tells what it is.
      const type: unknown = e.type;
      return typeof type === 'string' ? ERROR_TYPES[type] : undefined;
    }
    const status = given;
    return this.statusClassOf(status);
  }

  /** The request of the Messages API. */
  private _paramsOf(prompt: LlmPrompt): MessageCreateParamsNonStreaming {
    const isCached = prompt.promptCache;
    const reasoning = prompt.reasoning;
    const budget = reasoning?.budgetTokens;
    const thinking: ThinkingConfigParam | undefined =
      reasoning === undefined
        ? undefined
        : budget === undefined
          ? { type: 'adaptive', display: 'summarized' }
          : { type: 'enabled', budget_tokens: budget, display: 'summarized' };
    const outputConfig: OutputConfig = {
      ...(prompt.output === undefined
        ? {}
        : { format: { type: 'json_schema', schema: { ...prompt.output.schema } } }),
      ...(reasoning?.effort === undefined ? {} : { effort: reasoning.effort }),
    };
    const tools = prompt.tools.map((t, index): Tool => ({
      name: t.name,
      description: t.description,
      input_schema: { type: 'object' as const, properties: {}, ...t.parameters },
      ...(isCached && index === prompt.tools.length - 1 ? CACHED : {}),
    }));
    return {
      model: prompt.model,
      max_tokens: prompt.maxTokens ?? DEFAULT_MAX_TOKENS + (budget ?? 0),
      messages: this._messagesOf(prompt.messages, isCached),
      ...(prompt.system === undefined
        ? {}
        : {
            system: isCached ? [{ type: 'text', text: prompt.system, ...CACHED }] : prompt.system,
          }),
      ...(tools.length === 0 ? {} : { tools, tool_choice: this._toolChoiceOf(prompt) }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { top_p: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop_sequences: [...prompt.stop] }),
      ...(Object.keys(outputConfig).length === 0 ? {} : { output_config: outputConfig }),
      ...(thinking === undefined ? {} : { thinking }),
    };
  }

  /**
   * The messages of the API; a tool message becomes a user message, same roles are joined. With
   * the cache, the last block of the message before the last ends the cached prefix.
   */
  private _messagesOf(messages: readonly LlmPromptMessage[], isCached: boolean): MessageParam[] {
    const result: { role: 'user' | 'assistant'; content: ContentBlockParam[] }[] = [];
    for (const message of messages) {
      const role = message.role === 'assistant' ? 'assistant' : 'user';
      const blocks = this._blocksOf(message);
      const last = result.at(-1);
      if (last?.role === role) {
        last.content.push(...blocks);
      } else {
        result.push({ role, content: blocks });
      }
    }
    const before = result.at(-2)?.content;
    if (isCached && before !== undefined) {
      const at = before.findLastIndex(
        (b) => b.type !== 'thinking' && b.type !== 'redacted_thinking',
      );
      const block = before[at];
      if (block !== undefined && block.type !== 'thinking' && block.type !== 'redacted_thinking') {
        before[at] = { ...block, ...CACHED };
      }
    }
    return result;
  }

  /** The content blocks of a message. */
  private _blocksOf(message: LlmPromptMessage): ContentBlockParam[] {
    switch (message.role) {
      case 'user':
        return message.content.flatMap((p): ContentBlockParam[] => {
          switch (p.type) {
            case 'text':
              return [{ type: 'text', text: p.text }];
            case 'image':
              return [
                {
                  type: 'image',
                  source:
                    p.url === undefined
                      ? { type: 'base64', media_type: p.mediaType as ImageMediaType, data: p.data }
                      : { type: 'url', url: p.url },
                },
              ];
            case 'file':
              return [this._documentOf(p)];
            case 'audio':
              // Never here: Claude takes no audio (audioTypes is empty), so the base refuses it.
              return [];
          }
        });
      case 'assistant':
        return message.content.flatMap((p): ContentBlockParam[] => {
          switch (p.type) {
            case 'reasoning':
              // Thinking goes back signed; reasoning of another provider has no signature.
              return p.data !== undefined
                ? [{ type: 'redacted_thinking', data: p.data }]
                : p.signature === undefined
                  ? []
                  : [{ type: 'thinking', thinking: p.text, signature: p.signature }];
            case 'text':
              return p.text === '' ? [] : [{ type: 'text', text: p.text }];
            case 'tool-call':
              return [{ type: 'tool_use', id: p.id, name: p.name, input: p.input }];
          }
        });
      case 'tool':
        return message.content.map((r): ContentBlockParam => ({
          type: 'tool_result',
          tool_use_id: r.id,
          content: r.output,
          ...(r.isError === true ? { is_error: true } : {}),
        }));
    }
  }

  private _toolChoiceOf(prompt: LlmPrompt): ToolChoice {
    const choice = prompt.toolChoice;
    switch (choice) {
      case 'auto':
        return { type: 'auto' };
      case 'none':
        return { type: 'none' };
      case 'required':
        return { type: 'any' };
      default:
        return { type: 'tool', name: choice.name };
    }
  }

  /** A document block of a file: a PDF inline or by URL, a text file as its text. */
  private _documentOf(file: LlmFilePart): DocumentBlockParam {
    const title = file.name === undefined ? {} : { title: file.name };
    if (file.url !== undefined) {
      return { type: 'document', source: { type: 'url', url: file.url }, ...title };
    }
    if (file.mediaType === 'text/plain') {
      const data = Buffer.from(file.data, 'base64').toString('utf8');
      return {
        type: 'document',
        source: { type: 'text', media_type: 'text/plain', data },
        ...title,
      };
    }
    return {
      type: 'document',
      source: { type: 'base64', media_type: 'application/pdf', data: file.data },
      ...title,
    };
  }

  /** The thinking, the text and the tool calls of the answer; other blocks are left out. */
  private _contentOf(blocks: readonly ContentBlock[]): LlmAssistantPart[] {
    const content: LlmAssistantPart[] = [];
    for (const block of blocks) {
      if (block.type === 'thinking') {
        content.push({ type: 'reasoning', text: block.thinking, signature: block.signature });
      } else if (block.type === 'redacted_thinking') {
        content.push({ type: 'reasoning', text: '', data: block.data });
      } else if (block.type === 'text' && block.text !== '') {
        content.push({ type: 'text', text: block.text });
      } else if (block.type === 'tool_use') {
        content.push(this.toolCallOf(block.id, block.name, block.input));
      }
    }
    return content;
  }

  /** The usage of the answer: the input with the cache, the cache and the thinking apart. */
  private _usageOf(usage: GivenUsage): LlmReply['usage'] {
    const written = usage.cache_creation_input_tokens ?? 0;
    const read = usage.cache_read_input_tokens ?? 0;
    return {
      inputTokens: (usage.input_tokens ?? 0) + written + read,
      outputTokens: usage.output_tokens ?? 0,
      cachedInputTokens: read,
      cacheWriteTokens: written,
      reasoningTokens: usage.output_tokens_details?.thinking_tokens ?? 0,
    };
  }

  /** The usage of a stream so far with the counts of a later event over it. */
  private _mergedUsageOf(before: GivenUsage, after: GivenUsage): GivenUsage {
    const merged: Record<string, unknown> = { ...before };
    for (const [key, value] of Object.entries(after)) {
      if (value != null) {
        merged[key] = value;
      }
    }
    return merged;
  }

  private _finishOf(reason: string | null | undefined): LlmFinish {
    return FINISHES[reason ?? 'end_turn'] ?? 'other';
  }

  /**
   * The options of a request: the signal, and the timeout of the call when one is on (the SDK's
   * ends at the headers; the signal stops the call at any time).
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
}
