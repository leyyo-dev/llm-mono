import { AsyncLocalStorage } from 'node:async_hooks';
import type { ChatRequest, ChatResponse, Config, Message, Ollama, Tool, ToolCall } from 'ollama';
import { DeveloperError, networkErrors, type HookSet } from '@leyyo/core';
import {
  LlmBase,
  LlmSetup,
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
import { LlmOllamaConfig, type LlmOllamaOptions } from './config/ollama.config.ts';
import { ollamaLibrary } from './ollama-library.ts';

/**
 * The setup of `LlmOllama`: `.configure(...)`, `.native(...)` with the config of the `Ollama`
 * client (`headers`, `fetch`, `proxy`; the address and the API key of the options win),
 * `.attach()`.
 */
export class LlmOllamaSetup extends LlmSetup<
  LlmOllama,
  LlmOllamaOptions,
  LlmOllamaOptions,
  Partial<Config>
> {}

/**
 * A model of Ollama, a local or self-hosted server:
 * `LlmOllama.create().configure(LLM_OLLAMA_CONFIG).attach()` reads `LLM_OLLAMA_*`,
 * `.configure({ baseUrl: 'http://localhost:11434', model: 'qwen2.5:1.5b', embeddingModel:
 * 'all-minilm' })` takes the options.
 *
 * Differences from the other drivers:
 * - Ollama has no tool choice. `none` sends no tools and `auto` the tools; `required` and
 *   `{ name }` cannot be forced: the tools are sent (only the named one for `{ name }`) and the
 *   system prompt asks the model to call one, which a small model may still ignore.
 * - Structured output is the JSON schema in `format`.
 * - Tool calls of older servers have no id; the driver makes one (`call_<n>`). A tool result is
 *   given back with the tool's name (`tool_name`), the only link Ollama knows.
 * - The library cancels only streams, all of them at once with `abort()`. The driver gives the
 *   client a `fetch` that adds the signal of the current call, so each call is cancelled alone.
 * - `reasoning` is `think` (the effort, or `true`); the thinking of a thinking model comes back
 *   as reasoning, never in the text. No budget.
 * - Images go inline only; no files, no audio (the chat API of Ollama takes only images).
 * - Ollama keeps the prompt it last ran in its cache and reuses its prefix on its own:
 *   `promptCache` changes nothing.
 * - The library has no retries: `maxRetries` above 0 stops `connect`.
 */
export class LlmOllama extends LlmBase<Ollama, LlmOllamaOptions> {
  private readonly _signals = new AsyncLocalStorage<AbortSignal>();
  private _calls = 0;

  /** @inheritDoc */
  override get hasReasoning(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasPromptCache(): boolean {
    return true;
  }

  private constructor(
    name: string,
    settings: LlmSettings<LlmOllamaOptions, LlmOllamaOptions>,
    library: Partial<Config> | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('ollama', name, settings, library, hooks);
  }

  /** The setup of an Ollama model. */
  static create(name?: string): LlmOllamaSetup {
    return new LlmOllamaSetup(
      name,
      (settings, n, library, hooks) => new LlmOllama(n, settings, library, hooks),
      LlmOllamaConfig,
      'LlmOllama',
    );
  }

  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: LlmOllamaOptions): readonly LlmTransport[] {
    // The library's own default is this machine; a host without a scheme is plain HTTP.
    const address = options.baseUrl ?? this.nativeOption('host') ?? 'http://127.0.0.1:11434';
    return typeof address === 'string'
      ? [
          {
            address,
            hasCredentials:
              options.apiKey !== undefined || this.nativeOption('headers') !== undefined,
          },
        ]
      : [];
  }

  /** @throws {DeveloperError} `leyyo.llm.ollama.no-retries` for `maxRetries` above 0. */
  protected async open(): Promise<Ollama> {
    const { baseUrl, apiKey, maxRetries } = this.resolved();
    if (maxRetries !== undefined && maxRetries > 0) {
      throw new DeveloperError('leyyo.llm.ollama.no-retries', 'The Ollama library does not retry', {
        llm: this.name,
        maxRetries,
        hint: 'The ollama library sends every call once; the driver does not retry for it, so maxRetries above 0 would be a promise nobody keeps.',
        fix: 'Leave maxRetries out (or 0) on an Ollama connection, and retry in the application where a failed call is worth it.',
      });
    }
    const config = this.libraryOptionsOf<Partial<Config>>(
      { host: baseUrl },
      { host: 'http://127.0.0.1:11434' },
    );
    const given = config.fetch;
    const signals = this._signals;
    // The API key joins the headers of `.native(...)`. The library adds OLLAMA_API_KEY of the
    // process for https://ollama.com when a call has no authorization: without an own one, the
    // authorization it added is taken off again, so the library never sends a variable of its own.
    const client: Partial<Config> =
      apiKey === undefined ? config : { ...config, headers: this._headersOf(config, apiKey) };
    const isAuthorized = new Headers(
      client.headers as ConstructorParameters<typeof Headers>[0],
    ).has('authorization');
    const signalled: typeof fetch = (input, init) => {
      const call = signals.getStore();
      const own = init?.signal ?? undefined;
      const signal =
        call === undefined ? own : own === undefined ? call : AbortSignal.any([own, call]);
      const options: RequestInit = { ...init, ...(signal === undefined ? {} : { signal }) };
      if (!isAuthorized) {
        options.headers = this._unauthorized(init?.headers);
      }
      return (given ?? globalThis.fetch)(input, options);
    };
    // Loaded on the first open: an application whose connections never open never loads it.
    const sdk = await ollamaLibrary.load();
    return new sdk.Ollama({ ...client, fetch: signalled });
  }

  /** The headers of a call without its authorization, which only the library could have added. */
  private _unauthorized(given: RequestInit['headers']): Headers {
    const headers = new Headers(given);
    headers.delete('authorization');
    return headers;
  }

  /** The headers of `.native(...)`, in any form `fetch` takes, with the API key as a bearer token. */
  private _headersOf(config: Partial<Config>, apiKey: string): Record<string, string> {
    const given: unknown = config.headers;
    const headers: Record<string, string> = {};
    new Headers(given as ConstructorParameters<typeof Headers>[0]).forEach((value, key) => {
      headers[key] = value;
    });
    headers['authorization'] = `Bearer ${apiKey}`;
    return headers;
  }

  protected shut(native: Ollama): Promise<void> {
    native.abort();
    return Promise.resolve();
  }

  // The library has no timeout of its own: the signal of the base carries the timeouts.
  protected async check(native: Ollama, check: LlmCheck): Promise<void> {
    await this._signals.run(check.signal, () => native.list());
  }

  protected async complete(native: Ollama, prompt: LlmPrompt): Promise<LlmReply> {
    const response = await this._signals.run(prompt.signal, () =>
      native.chat({ ...this._requestOf(prompt), stream: false }),
    );
    const content: LlmAssistantPart[] = [];
    const thinking = response.message.thinking ?? '';
    if (thinking !== '') {
      content.push({ type: 'reasoning', text: thinking });
    }
    const text = response.message.content;
    if (text !== '') {
      content.push({ type: 'text', text });
    }
    content.push(...(response.message.tool_calls ?? []).map((c) => this._callOf(c)));
    return this._replyOf(prompt, response, content);
  }

  protected async *streamReply(native: Ollama, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    // The fetch of the client already carries prompt.signal; abort() in finally ends the request
    // of a stream the caller stopped reading.
    const stream = await this._signals.run(prompt.signal, () =>
      native.chat({ ...this._requestOf(prompt), stream: true }),
    );
    try {
      let text = '';
      let reasoning = '';
      const calls: LlmToolCallPart[] = [];
      let last: ChatResponse | undefined;
      for await (const chunk of stream) {
        // Every event resets the idle timer of the base, also one that brings no text.
        yield { type: 'text', text: '' };
        const thought = chunk.message.thinking ?? '';
        if (thought !== '') {
          reasoning += thought;
          yield { type: 'reasoning', text: thought };
        }
        const piece = chunk.message.content;
        if (piece !== '') {
          text += piece;
          yield { type: 'text', text: piece };
        }
        calls.push(...(chunk.message.tool_calls ?? []).map((c) => this._callOf(c)));
        last = chunk;
      }
      // The last message of an answer says `done`; a body closed before it is a cut answer. The
      // library refuses such a stream itself; this keeps it so should it ever stop doing that.
      if (last?.done !== true) {
        throw this.truncated();
      }
      const content: LlmAssistantPart[] = [
        ...(reasoning === '' ? [] : [{ type: 'reasoning', text: reasoning } as const]),
        ...(text === '' ? [] : [{ type: 'text', text } as const]),
        ...calls,
      ];
      yield { type: 'reply', reply: this._replyOf(prompt, last, content) };
    } finally {
      stream.abort();
    }
  }

  protected async embedTexts(native: Ollama, embedding: LlmEmbedding): Promise<LlmEmbedded> {
    const response = await this._signals.run(embedding.signal, () =>
      native.embed({
        model: embedding.model,
        input: [...embedding.inputs],
        ...(embedding.dimensions === undefined ? {} : { dimensions: embedding.dimensions }),
      }),
    );
    return {
      model: response.model === '' ? embedding.model : response.model,
      vectors: response.embeddings,
      inputTokens: response.prompt_eval_count,
    };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (typeof e !== 'object' || e === null) {
      return undefined;
    }
    // The library does not export ResponseError; it is known by its name and status.
    const { name, status_code: status } = e as { name?: unknown; status_code?: unknown };
    if (name === 'ResponseError' && typeof status === 'number') {
      return this.statusClassOf(status);
    }
    return this._isNetwork(e) ? LlmUnavailableError : undefined;
  }

  /** Whether the error, or one of its causes, is a failure of the network. */
  private _isNetwork(e: object): boolean {
    let current: unknown = e;
    for (let depth = 0; depth < 5 && typeof current === 'object' && current !== null; depth++) {
      const { code, name, message } = current as {
        code?: unknown;
        name?: unknown;
        message?: unknown;
      };
      if (typeof code === 'string' && networkErrors.codes.has(code)) {
        return true;
      }
      if (name === 'TypeError' && message === 'fetch failed') {
        return true;
      }
      current = (current as { cause?: unknown }).cause;
    }
    return false;
  }

  /** The chat request of Ollama, without `stream`. */
  private _requestOf(prompt: LlmPrompt): ChatRequest {
    const choice = prompt.toolChoice;
    const tools =
      choice === 'none'
        ? []
        : typeof choice === 'string'
          ? prompt.tools
          : prompt.tools.filter((t) => t.name === choice.name);
    const forced =
      choice === 'required'
        ? 'You must answer by calling one of the tools.'
        : typeof choice === 'object'
          ? `You must answer by calling the tool ${choice.name}.`
          : undefined;
    const system = [prompt.system, forced].filter((s) => s !== undefined && s !== '').join('\n\n');
    const options = {
      ...(prompt.maxTokens === undefined ? {} : { num_predict: prompt.maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { top_p: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop: [...prompt.stop] }),
    };
    return {
      model: prompt.model,
      messages: [
        ...(system === '' ? [] : [{ role: 'system', content: system }]),
        ...prompt.messages.flatMap((m) => this._messagesOf(m)),
      ],
      ...(tools.length === 0
        ? {}
        : {
            tools: tools.map((t): Tool => ({
              type: 'function',
              function: {
                name: t.name,
                description: t.description,
                parameters: t.parameters ?? {
                  type: 'object',
                  properties: {},
                },
              },
            })),
          }),
      ...(prompt.output === undefined ? {} : { format: prompt.output.schema }),
      ...(prompt.reasoning === undefined ? {} : { think: prompt.reasoning.effort ?? true }),
      ...(Object.keys(options).length === 0 ? {} : { options }),
    };
  }

  /** The messages of Ollama for a message: a tool message is one message per result. */
  private _messagesOf(message: LlmPromptMessage): Message[] {
    switch (message.role) {
      case 'user': {
        const images = message.content.flatMap((p) =>
          p.type === 'image' && p.data !== undefined ? [p.data] : [],
        );
        return [
          {
            role: 'user',
            content: message.content
              .filter((p) => p.type === 'text')
              .map((p) => p.text)
              .join('\n'),
            ...(images.length === 0 ? {} : { images }),
          },
        ];
      }
      case 'assistant': {
        const calls = message.content.filter((p) => p.type === 'tool-call');
        return [
          {
            role: 'assistant',
            content: message.content
              .filter((p) => p.type === 'text')
              .map((p) => p.text)
              .join(''),
            ...(calls.length === 0
              ? {}
              : {
                  tool_calls: calls.map((c) => ({
                    function: { name: c.name, arguments: { ...c.input } },
                  })),
                }),
          },
        ];
      }
      case 'tool':
        return message.content.map((r) => ({
          role: 'tool',
          tool_name: r.name,
          content: r.isError === true ? `Error: ${r.output}` : r.output,
        }));
    }
  }

  /** A tool call of the answer, with the server's id or one made here. */
  private _callOf(call: ToolCall): LlmToolCallPart {
    const id = (call as { id?: unknown }).id;
    return this.toolCallOf(
      typeof id === 'string' && id !== '' ? id : `call_${String(++this._calls)}`,
      call.function.name,
      call.function.arguments,
    );
  }

  /** The reply of the last message of a chat. */
  private _replyOf(
    prompt: LlmPrompt,
    response: ChatResponse | undefined,
    content: LlmAssistantPart[],
  ): LlmReply {
    return {
      model: response === undefined || response.model === '' ? prompt.model : response.model,
      content,
      finish: this._finishOf(
        response?.done_reason,
        content.some((p) => p.type === 'tool-call'),
      ),
      usage: {
        inputTokens: response?.prompt_eval_count ?? 0,
        outputTokens: response?.eval_count ?? 0,
      },
    };
  }

  private _finishOf(reason: string | undefined, hasCalls: boolean): LlmFinish {
    if (hasCalls) {
      return 'tool-calls';
    }
    if (reason === undefined || reason === '' || reason === 'stop') {
      return 'stop';
    }
    return reason === 'length' ? 'length' : 'other';
  }
}
