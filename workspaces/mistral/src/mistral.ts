import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import type { Mistral, SDKOptions } from '@mistralai/mistralai';
import type { RetryConfig } from '@mistralai/mistralai/lib/retries';
import type {
  ChatCompletionRequest,
  ContentChunk,
  FunctionCall,
  ToolCall,
} from '@mistralai/mistralai/models/components';
import type { HookSet } from '@leyyo/core';
import {
  LlmBase,
  LlmRequestError,
  LlmSetup,
  LlmTimeoutError,
  LlmUnavailableError,
  type LlmAssistantPart,
  type LlmCheck,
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
  type LlmToolCallPart,
  type LlmTransport,
} from '@leyyo/llm';
import { LlmMistralConfig, type LlmMistralOptions } from './config/mistral.config.ts';
import { mistralLibrary } from './mistral-library.ts';

/**
 * The setup of `LlmMistral`: `.configure(...)`, `.native(...)` with the options of the `Mistral`
 * client (`retryConfig`, `httpClient`, `timeoutMs`, ...; the API key and the address of the options
 * win), `.attach()`.
 */
export class LlmMistralSetup extends LlmSetup<
  LlmMistral,
  LlmMistralOptions,
  LlmMistralOptions,
  SDKOptions
> {}

/** A message of the Chat Completion API. */
type MistralMessage = ChatCompletionRequest['messages'][number];

/** A tool call while it streams in. */
interface PendingCall {
  id: string;
  name: string;
  arguments: string | Record<string, unknown>;
}

/** The id the SDK fills in for a tool call that came without one. */
const MISSING_ID = 'null';

/** The first wait of a retry, then doubled up to `RETRY_MAX_MS`. */
const RETRY_FIRST_MS = 500;
const RETRY_MAX_MS = 8000;

/** The audio types of `input_audio` chunks (Voxtral), sent inline. */
const AUDIO_TYPES: readonly string[] = [
  'audio/wav',
  'audio/x-wav',
  'audio/mpeg',
  'audio/mp3',
  'audio/flac',
  'audio/ogg',
];

const FINISHES: Readonly<Record<string, LlmFinish>> = {
  stop: 'stop',
  length: 'length',
  model_length: 'length',
  tool_calls: 'tool-calls',
};

/**
 * A model of Mistral AI: `LlmMistral.create().configure(LLM_MISTRAL_CONFIG).attach()` reads
 * `LLM_MISTRAL_*`, `.configure({ apiKey, model: 'mistral-small-latest', embeddingModel:
 * 'mistral-embed' })` takes the options. It runs on the Chat Completion API of
 * `@mistralai/mistralai`; without an API key the client gets an empty one, never
 * `MISTRAL_API_KEY`. Differences from OpenAI: `required` tool choice is
 * sent as `any`; structured output is a `json_schema` response format with `schemaDefinition`;
 * tool call arguments may arrive as JSON text or as an object; tool call ids missing from an
 * answer are made up as 9 alphanumeric characters, the form Mistral takes back; thinking chunks
 * of reasoning models come back as reasoning, not text; `dimensions` of an embedding is sent as
 * `outputDimension`, which only some models take.
 *
 * Images go by URL or inline, PDFs as `document_url` chunks (an address, or the data as a data
 * URL), recordings (WAV, MP3, FLAC, OGG; the Voxtral models) as `input_audio` chunks, inline
 * only. `reasoning` is `reasoningEffort` (no budget). Mistral has no prompt cache to ask for.
 * The SDK retries by time, not by count: `maxRetries` 0 turns it off, `n` gives a backoff from
 * 0.5 s, doubled up to 8 s, that stops after the time of `n` waits, so about `n` retries.
 */
export class LlmMistral extends LlmBase<Mistral, LlmMistralOptions> {
  /** The signal of the running call, for the fetcher of the client (see `open`). */
  private readonly _signals = new AsyncLocalStorage<AbortSignal>();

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
    return true;
  }

  /** @inheritDoc */
  override get audioTypes(): readonly string[] {
    return AUDIO_TYPES;
  }

  /** @inheritDoc */
  override get hasReasoning(): boolean {
    return true;
  }

  private constructor(
    name: string,
    settings: LlmSettings<LlmMistralOptions, LlmMistralOptions>,
    library: SDKOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('mistral', name, settings, library, hooks);
  }

  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: LlmMistralOptions): readonly LlmTransport[] {
    const address = options.baseUrl ?? this.nativeOption('serverURL');
    return typeof address === 'string' ? [{ address }] : [];
  }

  /** The setup of a Mistral model. */
  static create(name?: string): LlmMistralSetup {
    return new LlmMistralSetup(
      name,
      (settings, n, library, hooks) => new LlmMistral(n, settings, library, hooks),
      LlmMistralConfig,
      'LlmMistral',
    );
  }

  protected async open(): Promise<Mistral> {
    const { apiKey, baseUrl, maxRetries } = this.resolved();
    const options = this.libraryOptionsOf<SDKOptions>(
      { apiKey, serverURL: baseUrl, retryConfig: this._retryOf(maxRetries) },
      { apiKey: '' },
    );
    // Loaded on the first open: an application whose connections never open never loads it.
    const { sdk } = await mistralLibrary.load();
    if (options.httpClient !== undefined) {
      return new sdk.Mistral(options);
    }
    // The SDK sends a clone of its request (`request.clone()`), and Node's fetch links the signal
    // of a clone to the original one weakly: after a garbage collection an abort (a timeout, the
    // caller) no longer reaches it, and the request stays open on the server. The fetcher sends it
    // with the signal of the call instead (llm-287).
    const fetcher = (input: Request | string | URL, init?: RequestInit): Promise<Response> => {
      const signal = this._signals.getStore();
      return fetch(input, signal === undefined ? init : { ...init, signal });
    };
    return new sdk.Mistral({ ...options, httpClient: new sdk.HTTPClient({ fetcher }) });
  }

  /** Runs `call` with `signal` as the signal the fetcher sends its requests with. */
  private _withSignal<T>(signal: AbortSignal, call: () => T): T {
    return this._signals.run(signal, call);
  }

  /** The retry of the SDK for a number of retries: none for 0, a backoff of about `n` waits. */
  private _retryOf(maxRetries: number | undefined): RetryConfig | undefined {
    if (maxRetries === undefined) {
      return undefined;
    }
    if (maxRetries === 0) {
      return { strategy: 'none' };
    }
    let elapsed = 0;
    for (let index = 0; index < maxRetries; index++) {
      elapsed += Math.min(RETRY_FIRST_MS * 2 ** index, RETRY_MAX_MS);
    }
    return {
      strategy: 'backoff',
      backoff: {
        initialInterval: RETRY_FIRST_MS,
        maxInterval: RETRY_MAX_MS,
        exponent: 2,
        maxElapsedTime: elapsed,
      },
      retryConnectionErrors: true,
    };
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  // The SDK's own `timeoutMs` is skipped when a signal is given, as it always is here; the signal
  // of the base carries the timeouts.
  protected async check(native: Mistral, check: LlmCheck): Promise<void> {
    await this._withSignal(check.signal, () =>
      native.models.list(undefined, { signal: check.signal }),
    );
  }

  protected async complete(native: Mistral, prompt: LlmPrompt): Promise<LlmReply> {
    const response = await this._withSignal(prompt.signal, () =>
      native.chat.complete(this._requestOf(prompt), { signal: prompt.signal }),
    );
    const choice = response.choices[0];
    const content: LlmAssistantPart[] = [];
    const thinking = this._thinkingOf(choice?.message?.content);
    if (thinking !== '') {
      content.push({ type: 'reasoning', text: thinking });
    }
    const text = this._textOf(choice?.message?.content);
    if (text !== '') {
      content.push({ type: 'text', text });
    }
    for (const call of choice?.message?.toolCalls ?? []) {
      content.push(this._callOf(call.id, call.function.name, call.function.arguments));
    }
    return {
      model: response.model,
      content,
      finish: this._finishOf(choice?.finishReason),
      usage: {
        inputTokens: response.usage.promptTokens ?? 0,
        outputTokens: response.usage.completionTokens ?? 0,
      },
    };
  }

  protected async *streamReply(native: Mistral, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await this._withSignal(prompt.signal, () =>
      native.chat.stream({ ...this._requestOf(prompt), stream: true }, { signal: prompt.signal }),
    );
    let model = prompt.model;
    let text = '';
    let reasoning = '';
    let finish: string | null | undefined;
    let usage = { inputTokens: 0, outputTokens: 0 };
    const calls: PendingCall[] = [];
    const slots = new Map<number, PendingCall>();
    for await (const event of stream) {
      // Every event resets the idle timer of the base, also one that brings no text.
      yield { type: 'text', text: '' };
      const chunk = event.data;
      model = chunk.model === '' ? model : chunk.model;
      if (chunk.usage !== undefined) {
        usage = {
          inputTokens: chunk.usage.promptTokens ?? 0,
          outputTokens: chunk.usage.completionTokens ?? 0,
        };
      }
      const choice = chunk.choices[0];
      if (choice === undefined) {
        continue;
      }
      finish = choice.finishReason ?? finish;
      const thought = this._thinkingOf(choice.delta.content);
      if (thought !== '') {
        reasoning += thought;
        yield { type: 'reasoning', text: thought };
      }
      const piece = this._textOf(choice.delta.content);
      if (piece !== '') {
        text += piece;
        yield { type: 'text', text: piece };
      }
      for (const [position, delta] of (choice.delta.toolCalls ?? []).entries()) {
        this._addDelta(calls, slots, delta.index ?? position, delta);
      }
    }
    if (finish == null) {
      throw this.truncated();
    }
    const content: LlmAssistantPart[] = [
      ...(reasoning === '' ? [] : [{ type: 'reasoning', text: reasoning } as const]),
      ...(text === '' ? [] : [{ type: 'text', text } as const]),
      ...calls
        .filter((c) => c.name !== '')
        .map((c) => this._callOf(c.id === '' ? undefined : c.id, c.name, c.arguments)),
    ];
    yield { type: 'reply', reply: { model, content, finish: this._finishOf(finish), usage } };
  }

  protected async embedTexts(native: Mistral, embedding: LlmEmbedding): Promise<LlmEmbedded> {
    const response = await this._withSignal(embedding.signal, () =>
      native.embeddings.create(
        {
          model: embedding.model,
          inputs: [...embedding.inputs],
          ...(embedding.dimensions === undefined ? {} : { outputDimension: embedding.dimensions }),
        },
        { signal: embedding.signal },
      ),
    );
    const vectors = response.data
      .map((d, position) => ({ index: d.index ?? position, embedding: d.embedding ?? [] }))
      .sort((a, b) => a.index - b.index)
      .map((d) => d.embedding);
    return { model: response.model, vectors, inputTokens: response.usage.promptTokens ?? 0 };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    // Not loaded yet: the error cannot be one of the library.
    const errors = mistralLibrary.loaded?.errors;
    if (errors === undefined) {
      return undefined;
    }
    const {
      ConnectionError,
      InvalidRequestError,
      MistralError,
      RequestTimeoutError,
      SDKValidationError,
    } = errors;
    if (e instanceof RequestTimeoutError) {
      return LlmTimeoutError;
    }
    if (e instanceof ConnectionError) {
      return LlmUnavailableError;
    }
    if (e instanceof InvalidRequestError || e instanceof SDKValidationError) {
      return LlmRequestError;
    }
    if (!(e instanceof MistralError)) {
      return undefined;
    }
    const status = e.statusCode;
    return this.statusClassOf(status);
  }

  /** The request of the Chat Completion API. */
  private _requestOf(prompt: LlmPrompt): ChatCompletionRequest {
    const system: MistralMessage[] =
      prompt.system === undefined ? [] : [{ role: 'system', content: prompt.system }];
    return {
      model: prompt.model,
      messages: [...system, ...prompt.messages.flatMap((m) => this._messagesOf(m))],
      ...(prompt.tools.length === 0
        ? {}
        : {
            tools: prompt.tools.map((t) => ({
              type: 'function' as const,
              function: {
                name: t.name,
                description: t.description,
                parameters: t.parameters ?? { type: 'object', properties: {} },
              },
            })),
            toolChoice: this._toolChoiceOf(prompt),
          }),
      ...(prompt.maxTokens === undefined ? {} : { maxTokens: prompt.maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { topP: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop: [...prompt.stop] }),
      ...(prompt.output === undefined
        ? {}
        : {
            responseFormat: {
              type: 'json_schema',
              jsonSchema: {
                name: prompt.output.name,
                schemaDefinition: prompt.output.schema,
                strict: true,
              },
            },
          }),
      ...(prompt.reasoning === undefined
        ? {}
        : { reasoningEffort: prompt.reasoning.effort ?? 'medium' }),
    };
  }

  /** The messages of the API for a message: a tool message is one message per result. */
  private _messagesOf(message: LlmPromptMessage): MistralMessage[] {
    switch (message.role) {
      case 'user':
        return [
          {
            role: 'user',
            content: message.content.map((p): ContentChunk => {
              switch (p.type) {
                case 'text':
                  return { type: 'text', text: p.text };
                case 'image':
                  return {
                    type: 'image_url',
                    imageUrl: p.url ?? `data:${p.mediaType};base64,${p.data}`,
                  };
                case 'file':
                  return {
                    type: 'document_url',
                    documentUrl: p.url ?? `data:${p.mediaType};base64,${p.data}`,
                    ...(p.name === undefined ? {} : { documentName: p.name }),
                  };
                case 'audio':
                  return { type: 'input_audio', inputAudio: p.data ?? '' };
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
                  toolCalls: calls.map((c) => ({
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
          toolCallId: r.id,
          name: r.name,
          content: r.isError === true ? `Error: ${r.output}` : r.output,
        }));
    }
  }

  private _toolChoiceOf(prompt: LlmPrompt): NonNullable<ChatCompletionRequest['toolChoice']> {
    const choice = prompt.toolChoice;
    if (typeof choice !== 'string') {
      return { type: 'function', function: { name: choice.name } };
    }
    return choice === 'required' ? 'any' : choice;
  }

  /**
   * Adds a streamed piece of a tool call to the calls collected so far. The SDK fills in index 0
   * for a piece without one, so pieces of several calls can share an index: a piece with another
   * id than the call at its index, or with a name while that call has another one already, starts
   * a new call. A name the call already has is not added again.
   */
  private _addDelta(
    calls: PendingCall[],
    slots: Map<number, PendingCall>,
    index: number,
    delta: ToolCall,
  ): void {
    const id = delta.id === undefined || delta.id === MISSING_ID ? '' : delta.id;
    const name = delta.function.name;
    let call = slots.get(index);
    const isOther =
      call !== undefined &&
      (id !== '' && call.id !== ''
        ? id !== call.id
        : name !== '' && call.name !== '' && name !== call.name);
    if (call === undefined || isOther) {
      call = { id: '', name: '', arguments: '' };
      calls.push(call);
      slots.set(index, call);
    }
    call.id = id === '' ? call.id : id;
    if (name !== call.name) {
      call.name += name;
    }
    const args = delta.function.arguments;
    if (typeof args !== 'string') {
      call.arguments = args;
    } else if (typeof call.arguments === 'string') {
      call.arguments += args;
    }
  }

  /** The text of a message content: the string, or the text chunks joined. */
  private _textOf(content: string | readonly ContentChunk[] | null | undefined): string {
    if (typeof content === 'string') {
      return content;
    }
    return (content ?? [])
      .map((c) => (c.type === 'text' && 'text' in c && typeof c.text === 'string' ? c.text : ''))
      .join('');
  }

  /** The thinking of a message content: the text of its thinking chunks joined. */
  private _thinkingOf(content: string | readonly ContentChunk[] | null | undefined): string {
    if (typeof content === 'string') {
      return '';
    }
    return (content ?? [])
      .flatMap((c) => (c.type === 'thinking' ? c.thinking : []))
      .map((t) => (t.type === 'text' ? t.text : ''))
      .join('');
  }

  /**
   * A tool call of the answer, its arguments parsed when they came as JSON text.
   * @throws {LlmOutputError} for arguments that are not a JSON object.
   */
  private _callOf(
    id: string | undefined,
    name: string,
    args: FunctionCall['arguments'],
  ): LlmToolCallPart {
    const callId = id === undefined || id === '' || id === MISSING_ID ? this._newCallId() : id;
    return this.toolCallOf(callId, name, args);
  }

  /** A tool call id of 9 letters and digits, the form Mistral takes back. */
  private _newCallId(): string {
    return randomUUID().replaceAll('-', '').slice(0, 9);
  }

  private _finishOf(reason: string | null | undefined): LlmFinish {
    return FINISHES[reason ?? 'stop'] ?? 'other';
  }
}
