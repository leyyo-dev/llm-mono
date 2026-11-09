import Anthropic, { APIConnectionError, APIError, type ClientOptions } from '@anthropic-ai/sdk';
import type {
  ContentBlock,
  ContentBlockParam,
  MessageCreateParamsNonStreaming,
  MessageParam,
  ToolChoice,
} from '@anthropic-ai/sdk/resources/messages';
import { DeveloperError, type HookSet } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmQuotaError,
  LlmRequestError,
  LlmSetup,
  LlmUnavailableError,
  type LlmDelta,
  type LlmEmbedded,
  type LlmErrorClass,
  type LlmFinish,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmHook,
  type LlmSettings,
  type LlmTextPart,
  type LlmToolCallPart,
  type LlmUsage,
} from '@leyyo/llm';
import { LlmAnthropicConfig, type LlmAnthropicOptions } from './config/anthropic.config.ts';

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

/** The tokens Anthropic counts as input: the uncached ones and those written to or read from the cache. */
interface InputUsage {
  readonly input_tokens?: number | null;
  readonly cache_creation_input_tokens?: number | null;
  readonly cache_read_input_tokens?: number | null;
}

/** A block of the answer while it streams in, by its index. */
interface PendingBlock {
  type: 'text' | 'tool-call' | 'other';
  text: string;
  id: string;
  name: string;
  json: string;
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
 * - The input tokens include the tokens written to and read from the prompt cache.
 */
export class LlmAnthropic extends LlmBase<Anthropic, LlmAnthropicOptions> {
  override readonly hasEmbeddings: boolean = false;

  private constructor(
    name: string,
    settings: LlmSettings<LlmAnthropicOptions, LlmAnthropicOptions>,
    library: ClientOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('anthropic', name, settings, library, hooks);
  }

  /** The setup of an Anthropic model. */
  static create(name?: string): LlmAnthropicSetup {
    return new LlmAnthropicSetup(
      name,
      (settings, n, library, hooks) => new LlmAnthropic(n, settings, library, hooks),
      LlmAnthropicConfig,
    );
  }

  protected open(): Promise<Anthropic> {
    const { apiKey, baseUrl } = this.resolved();
    const library = this.libraryOptionsOf<ClientOptions>(
      { apiKey, baseURL: baseUrl },
      { baseURL: null },
    );
    // `null` keeps the client from reading ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN; it takes
    // one credential, so the one `.native(...)` did not give stays out.
    return Promise.resolve(
      new Anthropic({
        ...library,
        apiKey: library.apiKey ?? null,
        authToken: library.apiKey == null ? (library.authToken ?? null) : null,
      }),
    );
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected async check(native: Anthropic): Promise<void> {
    await native.models.list({ limit: 1 });
  }

  protected async complete(native: Anthropic, prompt: LlmPrompt): Promise<LlmReply> {
    const message = await native.messages.create(this._paramsOf(prompt), {
      signal: prompt.signal,
    });
    return {
      model: message.model,
      content: this._contentOf(message.content),
      finish: this._finishOf(message.stop_reason),
      usage: {
        inputTokens: this._inputOf(message.usage),
        outputTokens: message.usage.output_tokens,
      },
    };
  }

  protected async *streamReply(native: Anthropic, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await native.messages.create(
      { ...this._paramsOf(prompt), stream: true },
      { signal: prompt.signal },
    );
    let model = prompt.model;
    let finish: string | null = null;
    let usage: LlmUsage = { inputTokens: 0, outputTokens: 0 };
    const blocks: (PendingBlock | undefined)[] = [];
    for await (const event of stream) {
      switch (event.type) {
        case 'message_start':
          model = event.message.model;
          usage = {
            inputTokens: this._inputOf(event.message.usage),
            outputTokens: event.message.usage.output_tokens,
          };
          break;
        case 'message_delta':
          finish = event.delta.stop_reason ?? finish;
          usage = {
            inputTokens:
              event.usage.input_tokens == null ? usage.inputTokens : this._inputOf(event.usage),
            outputTokens: event.usage.output_tokens,
          };
          break;
        case 'content_block_start': {
          const block = event.content_block;
          const pending: PendingBlock = { type: 'other', text: '', id: '', name: '', json: '' };
          if (block.type === 'text') {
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
          }
          break;
        }
        case 'content_block_stop':
        case 'message_stop':
          break;
      }
    }
    const content: (LlmTextPart | LlmToolCallPart)[] = [];
    for (const block of blocks) {
      if (block?.type === 'text' && block.text !== '') {
        content.push({ type: 'text', text: block.text });
      } else if (block?.type === 'tool-call') {
        content.push(this._callOf(block.id, block.name, this._parsed(block.json)));
      }
    }
    yield {
      type: 'reply',
      reply: { model, content, finish: this._finishOf(finish), usage },
    };
  }

  protected embedTexts(): Promise<LlmEmbedded> {
    return Promise.reject(
      new DeveloperError('leyyo.llm.no-embeddings', 'This LLM makes no embeddings', {
        llm: this.name,
        tech: this.tech,
        hint: `The ${this.tech} driver makes no embeddings (hasEmbeddings is false), so embed cannot run on it.`,
        fix: "Embed on a connection whose driver makes embeddings, e.g. LlmOpenai.named('embedding').configure(LLM_OPENAI_CONFIG) and llms.get('embedding').embed({ inputs }); check llm.hasEmbeddings before calling embed.",
      }),
    );
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (e instanceof APIConnectionError) {
      return LlmUnavailableError;
    }
    if (!(e instanceof APIError)) {
      return undefined;
    }
    // The SDK types the status of a caught APIError as any.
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

  /** The request of the Messages API. */
  private _paramsOf(prompt: LlmPrompt): MessageCreateParamsNonStreaming {
    return {
      model: prompt.model,
      max_tokens: prompt.maxTokens ?? DEFAULT_MAX_TOKENS,
      messages: this._messagesOf(prompt.messages),
      ...(prompt.system === undefined ? {} : { system: prompt.system }),
      ...(prompt.tools.length === 0
        ? {}
        : {
            tools: prompt.tools.map((t) => ({
              name: t.name,
              description: t.description,
              input_schema: { type: 'object' as const, properties: {}, ...t.parameters },
            })),
            tool_choice: this._toolChoiceOf(prompt),
          }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { top_p: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop_sequences: [...prompt.stop] }),
      ...(prompt.output === undefined
        ? {}
        : {
            output_config: { format: { type: 'json_schema', schema: { ...prompt.output.schema } } },
          }),
    };
  }

  /** The messages of the API; a tool message becomes a user message, same roles are joined. */
  private _messagesOf(messages: readonly LlmPromptMessage[]): MessageParam[] {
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
    return result;
  }

  /** The content blocks of a message. */
  private _blocksOf(message: LlmPromptMessage): ContentBlockParam[] {
    switch (message.role) {
      case 'user':
        return message.content.map((p): ContentBlockParam =>
          p.type === 'text'
            ? { type: 'text', text: p.text }
            : {
                type: 'image',
                source: {
                  type: 'base64',
                  media_type: p.mediaType as ImageMediaType,
                  data: p.data,
                },
              },
        );
      case 'assistant':
        return message.content
          .filter((p) => p.type !== 'text' || p.text !== '')
          .map((p): ContentBlockParam =>
            p.type === 'text'
              ? { type: 'text', text: p.text }
              : { type: 'tool_use', id: p.id, name: p.name, input: p.input },
          );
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

  /** The text and the tool calls of the answer; other blocks (thinking, ...) are left out. */
  private _contentOf(blocks: readonly ContentBlock[]): (LlmTextPart | LlmToolCallPart)[] {
    const content: (LlmTextPart | LlmToolCallPart)[] = [];
    for (const block of blocks) {
      if (block.type === 'text' && block.text !== '') {
        content.push({ type: 'text', text: block.text });
      } else if (block.type === 'tool_use') {
        content.push(this._callOf(block.id, block.name, block.input));
      }
    }
    return content;
  }

  /** A tool call; an input that is not an object becomes an empty object. */
  private _callOf(id: string, name: string, input: unknown): LlmToolCallPart {
    const isObject = typeof input === 'object' && input !== null && !Array.isArray(input);
    return {
      type: 'tool-call',
      id,
      name,
      input: isObject ? (input as Record<string, unknown>) : {},
    };
  }

  /** The JSON of streamed tool input; text that is not JSON gives `undefined`. */
  private _parsed(json: string): unknown {
    try {
      return JSON.parse(json === '' ? '{}' : json) as unknown;
    } catch {
      // Input that is not JSON stays an empty object; the tool's own checks report it.
      return undefined;
    }
  }

  private _inputOf(usage: InputUsage): number {
    return (
      (usage.input_tokens ?? 0) +
      (usage.cache_creation_input_tokens ?? 0) +
      (usage.cache_read_input_tokens ?? 0)
    );
  }

  private _finishOf(reason: string | null | undefined): LlmFinish {
    return FINISHES[reason ?? 'end_turn'] ?? 'other';
  }
}
