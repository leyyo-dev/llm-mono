import {
  BaseError,
  config,
  type Connection,
  type ConnectionDirection,
  connections,
  DeveloperError,
  logger,
  RuleViolationError,
  sourceHookTool,
  type HookSet,
  sourceSettings,
  transportPolicy,
  type SourceSettings,
  ValidationError,
} from '@leyyo/core';
import { validator, z } from '@leyyo/rule-zod';
import { LlmAuthenticationError } from './llm-authentication.error.ts';
import { LlmCancelledError } from './llm-cancelled.error.ts';
import { LlmOutputError } from './llm-output.error.ts';
import { LlmProviderError } from './llm-provider.error.ts';
import { LlmQuotaError } from './llm-quota.error.ts';
import { LlmRequestError } from './llm-request.error.ts';
import { LlmStepLimitError } from './llm-step-limit.error.ts';
import { LlmTimeoutError } from './llm-timeout.error.ts';
import { LlmUnavailableError } from './llm-unavailable.error.ts';
import { LlmReasoningEffortItems, type LlmReasoningEffort } from './llm-reasoning-effort.ts';
import { LlmRoleItems } from './llm-role.ts';
import { LlmToolModeItems } from './llm-tool-mode.ts';
import { llmMetrics, type LlmOperation } from './metrics.ts';
import { llmHooks, type LlmHook } from './hooks.ts';
import { LlmAreaConfig } from './config/llm-area.config.ts';
import type { LlmConnectionScope } from './llm-connection-scope.ts';
import type { LlmOptions, LlmTransport } from './options.ts';
import type {
  LlmChatRequest,
  LlmChatResponse,
  LlmCheck,
  LlmChunk,
  LlmDelta,
  LlmEmbedding,
  LlmEmbedRequest,
  LlmEmbedResponse,
  LlmJsonSchema,
  LlmRanked,
  LlmReranked,
  LlmReranking,
  LlmRerankRequest,
  LlmRerankResponse,
  LlmMessage,
  LlmPrice,
  LlmPrompt,
  LlmPromptMessage,
  LlmPromptOutput,
  LlmPromptTool,
  LlmReasoning,
  LlmReasoningPart,
  LlmReply,
  LlmRunRequest,
  LlmRunResult,
  LlmSchema,
  LlmTextPart,
  LlmTool,
  LlmToolCall,
  LlmToolCallPart,
  LlmToolChoice,
  LlmToolHandler,
  LlmToolResultPart,
  LlmUsage,
} from './types.ts';
import { FQN } from './leyyo/namespace.ts';

/** The marks around a Markdown code block. */
const FENCE = '```';

const log = logger.named(FQN.of('LlmBase'));

/** One of the error classes a driver maps the errors of its library to. */
export type LlmErrorClass =
  | typeof LlmUnavailableError
  | typeof LlmTimeoutError
  | typeof LlmAuthenticationError
  | typeof LlmQuotaError
  | typeof LlmRequestError
  | typeof LlmProviderError;

const NAME = /^[a-z][a-z0-9]*(-[a-z0-9]+)*$/;
const TOOL_NAME = /^[A-Za-z0-9_-]{1,64}$/;
const MAX_STEPS = 100;
/** The scopes of a driver that opens one client for the process. */
const PROCESS_SCOPE: readonly LlmConnectionScope[] = Object.freeze(['process']);
const DEFAULT_STEPS = 10;
/** What the model gets for a tool that threw; the error itself is logged, never sent. */
const TOOL_FAILED = 'The tool failed.';
const MIN_BUDGET = 1024;
const MEDIA_TYPE = /^[a-z]+\/[a-z0-9.+-]+$/;
const AUDIO_TYPE = /^audio\/[a-z0-9.+-]+$/;
const URL_SCHEMES = ['https:', 'http:', 'gs:', 's3:'];

/**
 * Codes of undici (Node's `fetch`) for an answer whose headers or body did not come within its own
 * `headersTimeout` or `bodyTimeout` (5 minutes by default): a call that took too long, never a
 * provider that cannot be reached, so an optional connection is not marked down for it.
 */
const STALL_CODES: ReadonlySet<string> = new Set([
  'UND_ERR_HEADERS_TIMEOUT',
  'UND_ERR_BODY_TIMEOUT',
]);

/** The error classes of the package; an error of them is never mapped again. */
const OWN_ERRORS: readonly (abstract new (...args: never[]) => BaseError)[] = [
  LlmUnavailableError,
  LlmTimeoutError,
  LlmAuthenticationError,
  LlmQuotaError,
  LlmRequestError,
  LlmProviderError,
  LlmOutputError,
  LlmStepLimitError,
  LlmCancelledError,
];

/** The embeddings a driver gives back. */
export interface LlmEmbedded {
  /** The model that answered. */
  readonly model: string;
  /** One vector per input, in the order of the inputs. */
  readonly vectors: readonly (readonly number[])[];
  /** The tokens of the inputs; 0 when the provider does not say. */
  readonly inputTokens: number;
}

/** The name of a connection created without one, the same as every leyyo connection's. */
export const LLM_DEFAULT_NAME = 'main';

/**
 * `timeoutMs` when the options give none: 10 minutes for a whole chat or embedding. A ceiling
 * that only stops waiting forever; long answers of reasoning models take minutes.
 */
export const LLM_DEFAULT_TIMEOUT_MS = 600_000;

/** `streamIdleTimeoutMs` when the options give none: 2 minutes without a chunk of a stream. */
export const LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS = 120_000;

/** `pingTimeoutMs` when the options give none: 15 seconds for a health check. */
export const LLM_DEFAULT_PING_TIMEOUT_MS = 15_000;

/** The timeouts of the options and their defaults; 0 turns one off. */
const TIMEOUTS = {
  timeoutMs: LLM_DEFAULT_TIMEOUT_MS,
  streamIdleTimeoutMs: LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS,
  pingTimeoutMs: LLM_DEFAULT_PING_TIMEOUT_MS,
} as const;

/** A timeout of the options. */
type LlmTimeoutKey = keyof typeof TIMEOUTS;

/**
 * The reasoning budget of an effort, for the providers that take a budget of tokens instead of
 * an effort (`budgetOf` of `LlmBase`).
 */
export const LLM_REASONING_BUDGETS: Readonly<Record<LlmReasoningEffort, number>> = {
  low: 1024,
  medium: 4096,
  high: 16384,
};

/**
 * Where a connection takes its settings from, given by its setup: the options themselves, or the
 * config section to read them from at bootstrap (`SourceSettings` of `@leyyo/core`).
 */
export type LlmSettings<O extends object, C extends object> = SourceSettings<O, C>;

/**
 * What only the packages of leyyo use of a connection (`nam.1.6`).
 * @internal
 */
export interface LlmBaseLeyyo<O> {
  /** The options of the connection, read from its config on the first call (after the load). */
  options(): O;
  /** What `.native(...)` gave the driver; `undefined` without it. */
  readonly library: unknown;
  /**
   * Whether the connection opens at start: `LLM_EAGER`, else its own `eager`. Reads its options
   * (after the config load).
   */
  isEager(): boolean;
}

/** The work and the config key of each model option, for `leyyo.llm.no-model`. */
const NO_MODEL: Readonly<
  Record<'model' | 'embeddingModel' | 'rerankModel', { work: string; key: string }>
> = {
  model: { work: 'chat', key: 'MODEL' },
  embeddingModel: { work: 'embedding', key: 'EMBEDDING_MODEL' },
  rerankModel: { work: 'reranking', key: 'RERANK_MODEL' },
};

/**
 * A named connection to an LLM provider: its client and the defaults of its calls. Drivers extend
 * it; it opens on its first call (at bootstrap when it is eager) and the lifecycle closes it at
 * shutdown. The base checks every argument
 * before the driver sees it, runs the tool loop of `run` and measures every call. `N` is the
 * library's client, `O` the driver's options, `C` its config (`O` unless the driver says
 * otherwise).
 */
export abstract class LlmBase<
  N = unknown,
  O extends LlmOptions = LlmOptions,
  C extends object = O,
> {
  /**
   * The setup of the connection `main`, configured: `{Driver}.configure({ ... })`. The steps after
   * it (`.native(...)`, `.hook(...)`) chain; `.attach()` is optional: it builds the connection there
   * and returns it, else the connection is built when the application starts.
   */
  static configure<S extends { configure(value: never): S }>(
    this: { create(name?: string): S },
    value: Parameters<S['configure']>[0],
  ): S {
    return this.create().configure(value);
  }

  /** The setup of a connection with a name, configured next: `{Driver}.named('reports').configure({ ... })`. */
  static named<S extends { configure(value: never): S }>(
    this: { create(name?: string): S },
    name: string,
  ): Pick<S, 'configure'> {
    const setup = this.create(name);
    return { configure: (value) => setup.configure(value) };
  }

  /**
   * What the driver does with its provider: `outbound`, it only makes calls, so it opens on its
   * first call unless it is eager, and nothing inbound may be mounted on it (a developer error at
   * start). Read by `LlmHost` to decide when the connection opens (`connections.start` of
   * `@leyyo/core`).
   */
  static direction: ConnectionDirection = 'outbound';

  /**
   * Whether a connection of the driver opens at start when neither its own `eager` (option or
   * key) nor the area's `_EAGER` key says: off, so it opens on its first use. A memory driver
   * says `true`: it loads no library and opens nothing real, so its `native` reads right after
   * the start; `eager: false` still makes it open on its first use.
   */
  static defaultEager = false;

  /** The name of the connection, unique among the LLM connections of the process. */
  readonly name: string;
  /** The driver, e.g. `openai`. */
  readonly tech: string;
  /** Whether the provider makes embeddings; `embed` refuses to run when it does not. */
  readonly hasEmbeddings: boolean = true;
  /**
   * Whether the provider chats; `chat`, `stream` and `run` refuse to run when it does not (a
   * provider of embeddings and reranking only, such as Voyage or Jina).
   */
  readonly hasChat: boolean = true;
  /** Whether the provider reranks documents; `rerank` refuses to run when it does not. */
  readonly hasRerank: boolean = false;

  /** Whether the provider takes images by their address (`{ type: 'image', url }`). */
  // eslint-disable-next-line @typescript-eslint/class-literal-property-style -- a getter, so drivers may override it with a getter that reads their options
  get hasImageUrls(): boolean {
    return false;
  }

  /**
   * The media types the provider takes as file parts (`application/pdf`; `text/*` for every text
   * type); a file of another type is refused before the call. Empty when it takes none.
   */
  get fileTypes(): readonly string[] {
    return [];
  }

  /** Whether the provider takes files by their address (`{ type: 'file', url }`). */
  // eslint-disable-next-line @typescript-eslint/class-literal-property-style -- a getter, so drivers may override it with a getter that reads their options
  get hasFileUrls(): boolean {
    return false;
  }

  /**
   * The media types the provider takes as audio parts (`audio/wav`, `audio/mpeg`, ...; `audio/*`
   * for every audio type); a recording of another type is refused before the call. Empty when it
   * takes none.
   */
  get audioTypes(): readonly string[] {
    return [];
  }

  /** Whether the provider takes recordings by their address (`{ type: 'audio', url }`). */
  // eslint-disable-next-line @typescript-eslint/class-literal-property-style -- a getter, so drivers may override it with a getter that reads their options
  get hasAudioUrls(): boolean {
    return false;
  }

  /** Whether the provider reasons on request (`reasoning` of a chat). */
  // eslint-disable-next-line @typescript-eslint/class-literal-property-style -- a getter, so drivers may override it with a getter that reads their options
  get hasReasoning(): boolean {
    return false;
  }

  /** Whether the provider takes a budget of reasoning tokens (`reasoning.budgetTokens`). */
  // eslint-disable-next-line @typescript-eslint/class-literal-property-style -- a getter, so drivers may override it with a getter that reads their options
  get hasReasoningBudget(): boolean {
    return false;
  }

  /**
   * Whether the provider caches prompts (`promptCache` of a chat): with markers the driver sets, or
   * on its own.
   */
  // eslint-disable-next-line @typescript-eslint/class-literal-property-style -- a getter, so drivers may override it with a getter that reads their options
  get hasPromptCache(): boolean {
    return false;
  }
  private _native: N | undefined;
  /** The open under way, which concurrent `connect` calls and `close` wait for. */
  private _llmConnecting: Promise<void> | undefined;
  private readonly _llmSettings: LlmSettings<O, C>;
  private readonly _llmLibrary: unknown;
  private readonly _llmHooks: HookSet<LlmHook> | undefined;
  private _llmResolved: O | undefined;
  private _llmLeyyo: LlmBaseLeyyo<O> | undefined;
  private _llmOpenedAt = 0;

  /**
   * Takes the driver, the name, where the settings come from, what `.native(...)` gave and the
   * connection's own hooks (`.hook(...)` of its setup). Options given in code are checked here;
   * those of a config when they are read.
   * @throws {DeveloperError} `leyyo.llm.invalid-name`, `leyyo.llm.invalid-options`,
   * `leyyo.llm.unsupported-scope`, `leyyo.llm.eager-request`.
   */
  protected constructor(
    tech: string,
    name: string | undefined,
    settings: LlmSettings<O, C>,
    library?: unknown,
    hooks?: HookSet<LlmHook>,
  ) {
    const given = name ?? LLM_DEFAULT_NAME;
    if (!NAME.test(given)) {
      throw new DeveloperError('leyyo.llm.invalid-name', 'An LLM name is kebab-case', {
        name: given,
        hint: 'The name of a connection is part of its config keys, labels and lookups (llms.get(name)), so it is kebab-case.',
        fix: "Give the setup a kebab-case name: LlmOpenai.named('order-summary').configure(LLM_OPENAI_CONFIG).",
      });
    }
    this.tech = tech;
    this.name = given;
    this._llmSettings = settings;
    this._llmLibrary = library;
    this._llmHooks = hooks;
    if ('options' in settings) {
      this._assertOptions(settings.options);
      this._checkScope(settings.options);
      this._reportTransport(settings.options);
    }
  }

  /**
   * The view of the connection for the packages of leyyo.
   * @internal
   */
  get $leyyo(): LlmBaseLeyyo<O> {
    this._llmLeyyo ??= {
      options: () => this.resolved(),
      library: this._llmLibrary,
      isEager: () =>
        !this._isPerRequest(this._areaSettings()?.eager) &&
        (this._areaSettings()?.eager ??
          (this.resolved().eager ??
            (this.constructor as { defaultEager?: boolean }).defaultEager) === true),
    };
    return this._llmLeyyo;
  }

  /** What the driver does with its provider: the `static direction` of its class. */
  get direction(): ConnectionDirection {
    return (this.constructor as { direction?: ConnectionDirection }).direction ?? 'outbound';
  }

  /**
   * The model of a chat that names none, when the options give one. From a config it is known once
   * the config is loaded.
   */
  get model(): string | undefined {
    return this.resolved().model;
  }

  /** The model of an embedding that names none, when the options give one. */
  get embeddingModel(): string | undefined {
    return this.resolved().embeddingModel;
  }

  /** The model of a reranking that names none, when the options give one. */
  get rerankModel(): string | undefined {
    return this.resolved().rerankModel;
  }

  /**
   * The client of the driver's library, for what Leyyo does not offer. With `connectionScope`
   * `process` it is one object for the process; with `request` it may be the client of the
   * current request only: read it where it is used, never keep it in a field or across requests
   * (Workers refuse a socket of another request).
   * @throws {DeveloperError} `leyyo.llm.not-open` before `connect`.
   */
  get native(): N {
    if (this._native === undefined) {
      throw new DeveloperError(
        'leyyo.llm.not-open',
        'The native client exists once the connection is open',
        {
          llm: this.name,
          hint: 'The client of the library is created when the connection opens: on its first call (a chat, an embedding, a ping), or at bootstrap when it is eager; never when the setup is made.',
          fix: 'Await llm.connect() before reading .native, read it after a first call, or open the connection at start with .configure({ eager: true }) (LLM_EAGER=true); llm.isConnected tells whether it is open.',
        },
      );
    }
    return this._native;
  }

  /**
   * How long the client of the connection lives: `process` (default), one client opened once and
   * shared by every call until shutdown, so `native` is the same object for every call; `request`,
   * one client per request (an edge driver), so `native` belongs to the request that reads it and
   * is never kept beyond it. Read from the options, so after the config is loaded for a config
   * source.
   */
  get connectionScope(): LlmConnectionScope {
    return this._scopeOf(this.resolved());
  }

  /**
   * The connection scopes the driver runs: `process` only; a driver that opens a client per
   * request adds `request`. Asked while the connection is built, so a getter, never a field.
   */
  protected get connectionScopes(): readonly LlmConnectionScope[] {
    return PROCESS_SCOPE;
  }

  /** Whether the connection is open. */
  get isConnected(): boolean {
    return this._native !== undefined;
  }

  /**
   * Creates the client: its first call does (a chat, a stream, an embedding, a ping), or `LlmHost`
   * at bootstrap for an eager connection, after the config is loaded. The driver loads its library
   * here. It makes no call to the provider, so a provider that is down does not stop the start
   * (`ping` checks it). Does nothing when it is open; concurrent calls share one open. Once open,
   * the hooks of `llms.hook(...)` are told (`opened`).
   * @throws {LlmProviderError} and the other error classes, mapped from the library's error.
   * @param signal aborts the open (the deadline of a shared first open, `CONNECTIONS_OPEN_TIMEOUT_MS`
   * of `@leyyo/core`): it fails at once, so the next call opens again, and a client that opens
   * anyway is closed.
   */
  async connect(signal?: AbortSignal): Promise<void> {
    if (this._native !== undefined) {
      return;
    }
    // One open at a time: a probe and an explicit call share it, so no client is made twice and
    // left open.
    this._llmConnecting ??= this._open(signal).finally(() => {
      this._llmConnecting = undefined;
    });
    await this._llmConnecting;
  }

  /**
   * Opens the client, or fails as soon as `signal` aborts; a client that still opens after that is
   * closed when it arrives.
   */
  private async _openWithin(signal: AbortSignal | undefined): Promise<N> {
    if (signal === undefined) {
      return this.open();
    }
    const params = { llm: this.name, tech: this.tech, op: 'connect', reason: 'aborted' };
    if (signal.aborted) {
      throw new LlmUnavailableError(params);
    }
    const aborted = Promise.withResolvers<never>();
    const state = { isAborted: false };
    const onAbort = (): void => {
      state.isAborted = true;
      aborted.reject(new LlmUnavailableError(params));
    };
    signal.addEventListener('abort', onAbort, { once: true });
    const opening = (async () => this.open())();
    try {
      return await Promise.race([opening, aborted.promise]);
    } catch (e) {
      if (state.isAborted) {
        // An open that fails late opened nothing; a client that fails to close is logged.
        void opening.then(
          (late) =>
            Promise.resolve()
              .then(() => this.shut(late))
              .catch((f: unknown) => {
                log.warn('a client that opened after its open was aborted failed to close', f, {
                  llm: this.name,
                  tech: this.tech,
                });
              }),
          () => undefined,
        );
      }
      throw e;
    } finally {
      signal.removeEventListener('abort', onAbort);
    }
  }

  /** Makes the client and tells the hooks; `connect` runs it once at a time. */
  private async _open(signal: AbortSignal | undefined): Promise<void> {
    // A missing or wrong config is the config's error, never one of the provider.
    this.resolved();
    await this._measured('connect', async () => {
      try {
        this._native = await this._openWithin(signal);
      } catch (e) {
        throw this.mapError(e, 'connect');
      }
    });
    this._llmOpenedAt = Date.now();
    sourceHookTool.opened(llmHooks, {
      area: 'llm',
      tech: this.tech,
      name: this.name,
      driver: this,
      settings: this._llmSettings,
      options: this.resolved(),
      library: this._llmLibrary,
      own: this._llmHooks,
    });
  }

  /**
   * Closes the client; the lifecycle calls it at shutdown. Does nothing when it is closed. The
   * hooks are told (`closed`), also when the library fails to close it.
   * @throws {LlmProviderError} and the other error classes, mapped from the library's error.
   */
  async close(): Promise<void> {
    // A connect still under way (another connection failed the start meanwhile) ends first, so the
    // client it makes is closed here instead of staying open; its failure is the connect's own.
    await this._llmConnecting?.catch(() => undefined);
    const native = this._native;
    if (native === undefined) {
      return;
    }
    this._native = undefined;
    try {
      await this.shut(native);
    } catch (e) {
      throw this.mapError(e, 'close');
    } finally {
      sourceHookTool.closed(llmHooks, {
        area: 'llm',
        tech: this.tech,
        name: this.name,
        openedAt: this._llmOpenedAt,
        own: this._llmHooks,
      });
    }
  }

  /**
   * The health check: one cheap call that needs the provider to answer and to take the
   * credentials, e.g. listing the models; never a chat.
   * @throws {LlmUnavailableError} when the connection is not open, and the other error classes.
   */
  ping(): Promise<void> {
    return this._measured('ping', () =>
      this._call('ping', undefined, 'pingTimeoutMs', (native, signal, timeoutMs) =>
        this.check(native, { signal, ...(timeoutMs === undefined ? {} : { timeoutMs }) }),
      ),
    );
  }

  /**
   * Sends a chat and waits for the whole answer.
   * @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.no-model`.
   * @throws {LlmRequestError} for an unknown model or a prompt the model does not take.
   * @throws {LlmOutputError} when structured output was asked and the answer is not JSON.
   * @throws {LlmCancelledError} when the caller's signal aborted it.
   */
  chat(request: LlmChatRequest): Promise<LlmChatResponse> {
    return this._measured('chat', async () => {
      if (!this.hasChat) {
        throw this.noChat();
      }
      const prompt = this._promptOf(request);
      const reply = await this._call(
        'chat',
        request.signal,
        'timeoutMs',
        (native, signal, timeoutMs) =>
          this.complete(native, {
            ...prompt,
            signal,
            ...(timeoutMs === undefined ? {} : { timeoutMs }),
          }),
      );
      return this._responseOf(prompt, reply, 'chat', request.output?.schema);
    });
  }

  /**
   * Sends a chat and gives the answer as it comes: `text` chunks, then one `done` chunk with the
   * whole answer. It waits `streamIdleTimeoutMs` for each chunk of the provider; the time the
   * caller takes with a chunk never counts. A caller that stops reading (`break`, `return()`,
   * `throw()`) cancels the request of the provider; an error the caller throws into the stream
   * comes back as it is, never mapped or counted as an error of the provider.
   * @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.no-model`.
   * @yields {LlmChunk} The text as it comes, then the whole answer.
   * @throws {LlmUnavailableError} and the other errors of `chat`, while iterating.
   */
  async *stream(request: LlmChatRequest): AsyncGenerator<LlmChunk, void, undefined> {
    if (!this.hasChat) {
      throw this.noChat();
    }
    const connection = connections.find('llm', this.name);
    connection?.assertUp();
    const startedAt = performance.now();
    const prompt = this._promptOf(request);
    await this._ensureOpen(connection);
    const native = this._nativeOf('stream');
    // Aborted by the idle timeout, and by the finally of a stream that did not end.
    const own = new AbortController();
    const signal =
      request.signal === undefined ? own.signal : AbortSignal.any([request.signal, own.signal]);
    const idleMs = this._timeoutOf('streamIdleTimeoutMs');
    let timer: NodeJS.Timeout | undefined;
    let iterator: AsyncIterator<LlmDelta> | undefined;
    let isDone = false;
    try {
      let reply: LlmReply | undefined;
      for (;;) {
        let chunk: LlmChunk | undefined;
        // Only the wait for the provider is inside: the timer is off and errors are the caller's
        // while the caller holds a chunk (the yield below).
        try {
          if (idleMs !== undefined) {
            timer = setTimeout(() => {
              own.abort();
            }, idleMs);
          }
          iterator ??= this.streamReply(native, {
            ...prompt,
            signal,
            ...(idleMs === undefined ? {} : { timeoutMs: idleMs }),
          })[Symbol.asyncIterator]();
          const next = await this._raced(iterator.next(), signal, 'stream', request.signal, idleMs);
          clearTimeout(timer);
          if (next.done === true) {
            if (reply === undefined) {
              throw new LlmProviderError({ llm: this.name, op: 'stream', reason: 'no-answer' });
            }
            const response = this._responseOf(prompt, reply, 'stream', request.output?.schema);
            isDone = true;
            llmMetrics.measured(this.name, 'stream', 'ok', (performance.now() - startedAt) / 1000);
            connection?.report();
            chunk = { type: 'done', response };
          } else if (next.value.type === 'reply') {
            reply = next.value.reply;
          } else if (next.value.text !== '') {
            chunk = { type: next.value.type, text: next.value.text };
          }
        } catch (e) {
          clearTimeout(timer);
          llmMetrics.measured(this.name, 'stream', 'error', (performance.now() - startedAt) / 1000);
          const error = signal.aborted
            ? this._abortedError('stream', request.signal, idleMs)
            : this.mapError(e, 'stream');
          connection?.report(error);
          throw error;
        }
        if (chunk !== undefined) {
          yield chunk;
        }
        if (isDone) {
          return;
        }
      }
    } finally {
      clearTimeout(timer);
      if (!isDone) {
        // A stream the caller left, or that failed: the provider stops generating (and billing).
        own.abort();
      }
      // Not awaited: a driver stuck in a call ends its return only when that call does.
      iterator?.return?.().catch(() => undefined);
    }
  }

  /**
   * Runs a chat with tools until the model answers without calling one: every call of a tool
   * with code (`execute`) runs, its result goes back to the model, and the next chat follows.
   * A call of a tool without code ends the loop, for the application to answer. A forced tool
   * (`required`, `{ name }`) is forced in the first chat only.
   * @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.no-model`.
   * @throws {LlmStepLimitError} when the model still calls tools after `maxSteps` chats.
   * @throws {LlmUnavailableError} and the other errors of `chat`.
   */
  async run(request: LlmRunRequest): Promise<LlmRunResult> {
    if (!this.hasChat) {
      throw this.noChat();
    }
    const { maxSteps = DEFAULT_STEPS, tools: given, ...chat } = request;
    if (!Number.isInteger(maxSteps) || maxSteps < 1 || maxSteps > MAX_STEPS) {
      throw this._invalid(`maxSteps is an integer from 1 to ${String(MAX_STEPS)}`);
    }
    const handlers = new Map<string, LlmToolHandler>();
    const tools: LlmPromptTool[] = given.map((t) => {
      if ('execute' in t) {
        if (typeof t.execute !== 'function') {
          throw this._invalid(`the execute of the tool ${t.name} is not a function`);
        }
        handlers.set(t.name, t);
      }
      return this._toolOf(t);
    });
    const messages: LlmMessage[] = [...request.messages];
    const steps: LlmChatResponse[] = [];
    let usage: LlmUsage = { inputTokens: 0, outputTokens: 0 };
    for (let step = 0; step < maxSteps; step++) {
      const toolChoice: LlmToolChoice | undefined =
        step === 0 || chat.toolChoice === 'none' ? chat.toolChoice : 'auto';
      const response = await this.chat({
        ...chat,
        ...(toolChoice === undefined ? {} : { toolChoice }),
        tools,
        messages,
      });
      steps.push(response);
      messages.push(response.message);
      usage = this._usageSumOf(usage, response.usage);
      const calls = response.toolCalls;
      if (calls.length === 0 || calls.some((c) => !handlers.has(c.name))) {
        return { response, steps, messages, usage };
      }
      const results = await Promise.all(
        calls.map((c) => this._runTool(c, handlers.get(c.name), request.signal)),
      );
      messages.push({ role: 'tool', content: results });
    }
    throw new LlmStepLimitError({ llm: this.name, op: 'run', maxSteps });
  }

  /**
   * Turns texts into vectors.
   * @throws {DeveloperError} `leyyo.llm.no-embeddings` when the provider makes none,
   * `leyyo.llm.invalid-request`, `leyyo.llm.no-model`.
   * @throws {LlmRequestError} for an unknown model.
   * @throws {LlmCancelledError} when the caller's signal aborted it.
   */
  embed(request: LlmEmbedRequest): Promise<LlmEmbedResponse> {
    return this._measured('embed', async () => {
      if (!this.hasEmbeddings) {
        throw this.noEmbeddings();
      }
      const model = request.model ?? this.resolved().embeddingModel;
      if (model === undefined || model === '') {
        throw this._noModel('embeddingModel');
      }
      const { inputs, dimensions } = request;
      if (!Array.isArray(inputs) || inputs.length === 0) {
        throw this._invalid('inputs is a non-empty array');
      }
      if (!inputs.every((i) => typeof i === 'string' && i !== '')) {
        throw this._invalid('every input is a non-empty text');
      }
      if (dimensions !== undefined && (!Number.isInteger(dimensions) || dimensions < 1)) {
        throw this._invalid('dimensions is a positive integer');
      }
      const embedded = await this._call(
        'embed',
        request.signal,
        'timeoutMs',
        (native, signal, timeoutMs) =>
          this.embedTexts(native, {
            model,
            inputs,
            signal,
            ...(dimensions === undefined ? {} : { dimensions }),
            ...(timeoutMs === undefined ? {} : { timeoutMs }),
          }),
      );
      if (embedded.vectors.length !== inputs.length) {
        throw new LlmProviderError({
          llm: this.name,
          op: 'embed',
          reason: 'vector-count',
          expected: inputs.length,
          actual: embedded.vectors.length,
        });
      }
      llmMetrics.counted(this.name, embedded.model, 'input', embedded.inputTokens);
      return {
        model: embedded.model,
        vectors: embedded.vectors,
        inputTokens: embedded.inputTokens,
      };
    });
  }

  /**
   * Ranks documents by how well they fit a query, the best first.
   * @throws {DeveloperError} `leyyo.llm.no-rerank` when the provider reranks nothing,
   * `leyyo.llm.invalid-request`, `leyyo.llm.no-model`.
   * @throws {LlmRequestError} for an unknown model.
   * @throws {LlmCancelledError} when the caller's signal aborted it.
   */
  rerank(request: LlmRerankRequest): Promise<LlmRerankResponse> {
    return this._measured('rerank', async () => {
      if (!this.hasRerank) {
        throw this.noRerank();
      }
      const model = request.model ?? this.resolved().rerankModel;
      if (model === undefined || model === '') {
        throw this._noModel('rerankModel');
      }
      const { query, documents, topN } = request;
      if (typeof query !== 'string' || query === '') {
        throw this._invalid('query is a non-empty text');
      }
      if (!Array.isArray(documents) || documents.length === 0) {
        throw this._invalid('documents is a non-empty array');
      }
      if (!documents.every((d) => typeof d === 'string' && d !== '')) {
        throw this._invalid('every document is a non-empty text');
      }
      if (topN !== undefined && (!Number.isInteger(topN) || topN < 1)) {
        throw this._invalid('topN is a positive integer');
      }
      const reranked = await this._call(
        'rerank',
        request.signal,
        'timeoutMs',
        (native, signal, timeoutMs) =>
          this.rerankDocuments(native, {
            model,
            query,
            documents,
            signal,
            ...(topN === undefined ? {} : { topN }),
            ...(timeoutMs === undefined ? {} : { timeoutMs }),
          }),
      );
      const given: readonly string[] = documents;
      const results: LlmRanked[] = [];
      for (const { index, score } of reranked.results) {
        const document = given[index];
        if (!Number.isInteger(index) || document === undefined || typeof score !== 'number') {
          throw new LlmProviderError({
            llm: this.name,
            op: 'rerank',
            reason: 'result-index',
            index,
            documents: documents.length,
          });
        }
        results.push({ index, score, document });
      }
      results.sort((a, b) => b.score - a.score || a.index - b.index);
      llmMetrics.counted(this.name, reranked.model, 'input', reranked.inputTokens);
      return {
        model: reranked.model,
        results: topN === undefined ? results : results.slice(0, topN),
        inputTokens: reranked.inputTokens,
      };
    });
  }

  /**
   * Turns an error of the library into an error class of the package, the original as its cause.
   * An error of the package and an error of the platform that the driver does not map (a
   * `DeveloperError`) come back as they are. An `LlmQuotaError` carries `retryAfterMs` when the
   * provider's answer says when to try again (`retry-after-ms`, `Retry-After`).
   */
  mapError(e: unknown, op = 'chat'): BaseError {
    if (OWN_ERRORS.some((c) => e instanceof c)) {
      return e as BaseError;
    }
    // Before the driver: whatever class its library wraps it in, a stalled answer is a timeout.
    const stall = this._stallCodeOf(e, 0);
    if (stall !== undefined) {
      return LlmTimeoutError.from(e, { llm: this.name, op, reason: stall });
    }
    const cls = this.errorClassOf(e);
    if (cls !== undefined) {
      const retryAfterMs = cls === LlmQuotaError ? this._retryAfterMsOf(e) : undefined;
      return cls.from(e, {
        llm: this.name,
        op,
        ...(retryAfterMs === undefined ? {} : { retryAfterMs }),
      });
    }
    return e instanceof BaseError ? e : LlmProviderError.from(e, { llm: this.name, op });
  }

  /**
   * The undici code of an answer that stalled (`STALL_CODES`) in the error or its causes (`cause`,
   * the `$causes` and `sensitive.code` of a wrapped error), at most 5 levels deep.
   */
  private _stallCodeOf(e: unknown, depth: number): string | undefined {
    if (depth > 5 || typeof e !== 'object' || e === null) {
      return undefined;
    }
    const { code, cause } = e as { code?: unknown; cause?: unknown };
    if (typeof code === 'string' && STALL_CODES.has(code)) {
      return code;
    }
    if (e instanceof BaseError) {
      const own = e.sensitive['code'];
      if (typeof own === 'string' && STALL_CODES.has(own)) {
        return own;
      }
      for (const wrapped of e.$causes) {
        const found = this._stallCodeOf(wrapped, depth + 1);
        if (found !== undefined) {
          return found;
        }
      }
    }
    return this._stallCodeOf(cause, depth + 1);
  }

  /**
   * The addresses the driver opens with `options`, after its defaults and `.native(...)`
   * (`nativeOption`), for the transport policy of `@leyyo/core` (common-1660): checked at attach
   * for options given in code, when the config is read for a config section (at start). None by
   * default: a driver whose client the caller gives.
   */
  // eslint-disable-next-line @typescript-eslint/no-unused-vars -- the default reads nothing; drivers override it
  protected transportOf(_options: O): readonly LlmTransport[] {
    return [];
  }

  /** A value `.native(...)` gave for the library's client (`baseURL`), for `transportOf`. */
  protected nativeOption(key: string): unknown {
    const library = this._llmLibrary;
    return typeof library === 'object' && library !== null
      ? (library as Record<string, unknown>)[key]
      : undefined;
  }

  /**
   * Reports the addresses of `transportOf` to the transport policy of `@leyyo/core`.
   * @throws {DeveloperError} `leyyo.core.transport.refused` off loopback without verified TLS and
   * without an exception, `leyyo.core.transport.no-reason` for one without a reason in `staging` or
   * `production`.
   */
  private _reportTransport(options: O): void {
    const prefix = `LLM_${this.tech.replace(/-/g, '_').toUpperCase()}`;
    for (const i of this.transportOf(options)) {
      if (i.address.trim() === '') {
        // A missing address is the driver's own error, at its open.
        continue;
      }
      transportPolicy.check({
        kind: this.tech,
        name: this.name,
        address: i.address,
        tls: i.tls ?? (/^(https|wss):/i.test(i.address) ? 'verified' : 'none'),
        hasCredentials: i.hasCredentials ?? true,
        insecure: options.insecure,
        setting: `the address of the LLM connection (${prefix}_* or .native(...)), or ${prefix}_INSECURE_REASON`,
      });
    }
  }

  /**
   * The options, resolved once: those given in code, or the values of the config, read after the
   * config is loaded. Drivers read them when they open.
   * @throws {ConfigLoadError}, {DeveloperError} `leyyo.core.config.wrong-config`,
   * `leyyo.llm.invalid-options`, `leyyo.llm.unsupported-scope`, `leyyo.llm.eager-request`.
   */
  protected resolved(): O {
    if (this._llmResolved === undefined) {
      const read = sourceSettings.read(this._llmSettings, { area: 'llm', name: this.name });
      const options = 'options' in read ? read.options : this.toOptions(read.config);
      this._assertOptions(options);
      if (!('options' in read)) {
        // Options in code were checked at attach; a driver may turn the config's values.
        this._checkScope(options);
        this._reportTransport(options);
      }
      this._llmResolved = options;
    }
    return this._llmResolved;
  }

  /**
   * The options of a config: the config itself by default, since the config class implements the
   * options interface (`C` = `O`). A driver whose config differs (`dsr.3.5`) turns it here.
   */
  protected toOptions(values: C): O {
    return values as unknown as O;
  }

  /**
   * The options of the library's client: `defaults`, then what `.native(...)` gave, then `own`, the
   * values the driver takes from its options. `own` wins; where both set a value a warning is
   * logged. Values of `own` that are `undefined` are left out, so they never hide one of
   * `.native(...)`.
   */
  protected libraryOptionsOf<L extends object>(
    own: { readonly [K in keyof L]?: L[K] | undefined },
    defaults: Partial<L> = {},
  ): L {
    const library = (this._llmLibrary ?? {}) as Partial<L>;
    const given = Object.fromEntries(
      Object.entries(own).filter(([, v]) => v !== undefined),
    ) as Partial<L>;
    const overridden = Object.keys(given).filter(
      (k) => (library as Record<string, unknown>)[k] !== undefined,
    );
    if (overridden.length > 0) {
      log.warn('Options of .native(...) are overridden by the options', {
        llm: this.name,
        options: overridden,
      });
    }
    return { ...defaults, ...library, ...given } as L;
  }

  /**
   * A tool call of an answer, its arguments parsed: a JSON text (`''` is no arguments) or an
   * object. Arguments that are neither (a truncated or malformed text, an array, a number) fail the
   * answer instead of becoming `{}`, so `run` never executes a tool without its arguments. The
   * error leaves the arguments out, as they may hold personal data.
   * @throws {LlmOutputError} `reason: 'tool-arguments'`.
   * @see GDPR
   */
  protected toolCallOf(
    id: string,
    name: string,
    args: unknown,
    signature?: string,
  ): LlmToolCallPart {
    let input: unknown = args;
    if (args === undefined || args === '') {
      input = {};
    } else if (typeof args === 'string') {
      try {
        input = JSON.parse(args) as unknown;
      } catch {
        input = undefined;
      }
    }
    if (typeof input !== 'object' || input === null || Array.isArray(input)) {
      throw new LlmOutputError({
        llm: this.name,
        op: 'tool-call',
        reason: 'tool-arguments',
        tool: name,
      });
    }
    return {
      type: 'tool-call',
      id,
      name,
      input: input as Readonly<Record<string, unknown>>,
      ...(signature === undefined ? {} : { signature }),
    };
  }

  /** Creates the client of the library; no call to the provider. */
  protected abstract open(): Promise<N>;
  /** Closes the client of the library. */
  protected abstract shut(native: N): Promise<void>;
  /**
   * One cheap call that needs the provider to answer and to take the credentials; it passes the
   * signal of the check (and its timeout, where the library has one) to the library.
   */
  protected abstract check(native: N, check: LlmCheck): Promise<void>;
  /** Sends a chat and gives the whole answer. */
  protected abstract complete(native: N, prompt: LlmPrompt): Promise<LlmReply>;
  /** Sends a chat and gives text as it comes, the whole answer last. */
  protected abstract streamReply(native: N, prompt: LlmPrompt): AsyncIterable<LlmDelta>;
  /**
   * The error class of an HTTP status of a provider, the same for every driver: 401 and 403
   * refuse the key, 429 is a quota, 400, 404, 413 and 422 refuse the request, 408 and 504 are a
   * timeout, the rest of 5xx an unavailable provider; `undefined` for any other.
   */
  protected statusClassOf(status: number): LlmErrorClass | undefined {
    if (status === 401 || status === 403) {
      return LlmAuthenticationError;
    }
    if (status === 429) {
      return LlmQuotaError;
    }
    if (status === 400 || status === 404 || status === 413 || status === 422) {
      return LlmRequestError;
    }
    if (status === 408 || status === 504) {
      return LlmTimeoutError;
    }
    return status >= 500 ? LlmUnavailableError : undefined;
  }

  /** The error class of a library error; `undefined` for `LlmProviderError`. */
  protected abstract errorClassOf(e: unknown): LlmErrorClass | undefined;

  /**
   * Turns texts into vectors; never called when `hasEmbeddings` is `false`, so such a driver
   * rejects with `noEmbeddings()`.
   */
  protected abstract embedTexts(native: N, embedding: LlmEmbedding): Promise<LlmEmbedded>;

  /**
   * The developer error `leyyo.llm.no-embeddings` of `embed` on a driver that makes no embeddings;
   * such a driver's `embedTexts` rejects with it.
   */
  protected noEmbeddings(): DeveloperError {
    return new DeveloperError('leyyo.llm.no-embeddings', 'This LLM makes no embeddings', {
      llm: this.name,
      tech: this.tech,
      hint: `The ${this.tech} driver makes no embeddings (hasEmbeddings is false), so embed cannot run on it.`,
      fix: "Embed on a connection whose driver makes embeddings, e.g. LlmOpenai.named('embedding').configure(LLM_OPENAI_CONFIG) and llms.get('embedding').embed({ inputs }); check llm.hasEmbeddings before calling embed.",
    });
  }

  /**
   * Ranks documents; called only when `hasRerank` is `true`. A driver that reranks overrides it;
   * the base rejects with `noRerank()`.
   */
  // eslint-disable-next-line @typescript-eslint/no-unused-vars -- the base reranks nothing; drivers override it
  protected rerankDocuments(_native: N, _reranking: LlmReranking): Promise<LlmReranked> {
    return Promise.reject(this.noRerank());
  }

  /** The developer error `leyyo.llm.no-rerank` of `rerank` on a driver that reranks nothing. */
  protected noRerank(): DeveloperError {
    return new DeveloperError('leyyo.llm.no-rerank', 'This LLM reranks nothing', {
      llm: this.name,
      tech: this.tech,
      hint: `The ${this.tech} driver has no reranking (hasRerank is false), so rerank cannot run on it.`,
      fix: "Rerank on a connection whose driver reranks (Cohere, Voyage, Jina), e.g. LlmVoyage.create('rerank').configure(LLM_VOYAGE_CONFIG) and llms.get('rerank').rerank({ query, documents }); check llm.hasRerank before calling rerank.",
    });
  }

  /**
   * The developer error `leyyo.llm.no-chat` of `chat`, `stream` and `run` on a driver whose
   * provider does not chat.
   */
  protected noChat(): DeveloperError {
    return new DeveloperError('leyyo.llm.no-chat', 'This LLM does not chat', {
      llm: this.name,
      tech: this.tech,
      hint: `The ${this.tech} driver makes embeddings and rankings only (hasChat is false), so chat, stream and run cannot run on it.`,
      fix: 'Chat on a connection of a driver that chats (OpenAI, Anthropic, ...); check llm.hasChat before calling chat.',
    });
  }

  /**
   * The error of a stream that ended without its final event (the finish reason, `message_stop`,
   * `done`, ...): a proxy or the provider closed the body halfway, so the answer is cut and is
   * never given as a finished one. `LlmProviderError` with `reason: 'truncated'`.
   */
  protected truncated(): LlmProviderError {
    return new LlmProviderError({ llm: this.name, op: 'stream', reason: 'truncated' });
  }

  /**
   * The reasoning budget of a request: its `budgetTokens`, or the budget of its effort
   * (`LLM_REASONING_BUDGETS`, `medium` when it gives none). For drivers whose provider takes a
   * budget only.
   */
  protected budgetOf(reasoning: LlmReasoning): number {
    return reasoning.budgetTokens ?? LLM_REASONING_BUDGETS[reasoning.effort ?? 'medium'];
  }

  /** @throws {DeveloperError} `leyyo.llm.invalid-options`. */
  private _assertOptions(options: LlmOptions): void {
    const { maxRetries, prices } = options;
    if (maxRetries !== undefined && (!Number.isInteger(maxRetries) || maxRetries < 0)) {
      throw new DeveloperError(
        'leyyo.llm.invalid-options',
        'maxRetries is a whole number of at least 0',
        {
          name: this.name,
          maxRetries,
          hint: 'maxRetries counts the retries of a failed call the library makes on its own; 0 turns them off.',
          fix: 'Give maxRetries a whole number of at least 0 in the options or the config (LLM_{DRIVER}_MAX_RETRIES=2), or leave it out for the default of the library.',
        },
      );
    }
    for (const [model, price] of Object.entries(prices ?? {})) {
      if (!this._isPrice(price)) {
        throw new DeveloperError(
          'leyyo.llm.invalid-options',
          `The price of ${model} is not a price`,
          {
            name: this.name,
            model,
            hint: 'A price gives input and output (and optionally cachedInput and cacheWrite) per million tokens, as numbers of at least 0.',
            fix: "Give the model a price in the options: prices: { 'gpt-5-mini': { input: 0.25, output: 2, cachedInput: 0.025 } }.",
          },
        );
      }
    }
    const { maxTokens } = options;
    if (maxTokens !== undefined && (!Number.isInteger(maxTokens) || maxTokens < 1)) {
      throw new DeveloperError('leyyo.llm.invalid-options', 'maxTokens is a positive integer', {
        name: this.name,
        maxTokens,
        hint: 'maxTokens counts tokens, so it is a whole number of at least 1.',
        fix: 'Give maxTokens a positive integer in the options or the config (maxTokens: 1024), or leave it out for the default.',
      });
    }
    for (const key of Object.keys(TIMEOUTS) as LlmTimeoutKey[]) {
      const value = options[key];
      if (value !== undefined && (!Number.isInteger(value) || value < 0)) {
        throw new DeveloperError(
          'leyyo.llm.invalid-options',
          `${key} is a whole number of at least 0`,
          {
            name: this.name,
            [key]: value,
            hint: `${key} counts milliseconds, so it is a whole number; 0 turns the timeout off.`,
            fix: `Give ${key} a whole number of at least 0 in the options or the config (${key}: ${String(TIMEOUTS[key])}), or leave it out for the default of ${String(TIMEOUTS[key])}.`,
          },
        );
      }
    }
  }

  /**
   * Refuses a `connectionScope` the driver does not run, and `eager: true` with the request scope.
   * @throws {DeveloperError} `leyyo.llm.unsupported-scope`, `leyyo.llm.eager-request`.
   */
  private _checkScope(options: LlmOptions): void {
    const scope = this._scopeOf(options);
    if (this.connectionScopes.includes(scope)) {
      if (scope === 'request' && options.eager === true) {
        this._refuseEagerRequest('eager: true');
      }
      return;
    }
    const driver = this.constructor.name;
    throw new DeveloperError(
      'leyyo.llm.unsupported-scope',
      `${driver} (${this.name}) does not run with the connection scope ${scope}`,
      {
        llm: this.name,
        driver,
        scope,
        scopes: [...this.connectionScopes],
        hint: 'A client per request is for runtimes that forbid reusing a socket across requests (Cloudflare Workers); the drivers of Node.js open one client for the process.',
        fix: `Leave connectionScope out of the options of ${driver} (process), or use a driver that runs per request.`,
      },
    );
  }

  /** The `connectionScope` of the options; `process` without it. */
  private _scopeOf(options: LlmOptions): LlmConnectionScope {
    return options.connectionScope ?? 'process';
  }

  /**
   * Whether the connection has the request scope, so nothing opens it at start: its client opens
   * per request.
   * @throws {DeveloperError} `leyyo.llm.eager-request` when `LLM_EAGER` (`area`) turns it on.
   */
  private _isPerRequest(area: boolean | undefined): boolean {
    if (this._scopeOf(this.resolved()) !== 'request') {
      return false;
    }
    if (area === true) {
      this._refuseEagerRequest('LLM_EAGER=true');
    }
    return true;
  }

  /**
   * Refuses to open a connection with the request scope at start.
   * @throws {DeveloperError} `leyyo.llm.eager-request`.
   */
  private _refuseEagerRequest(given: string): never {
    const driver = this.constructor.name;
    throw new DeveloperError(
      'leyyo.llm.eager-request',
      `${driver} (${this.name}) opens a client per request and cannot open at start (${given})`,
      {
        llm: this.name,
        driver,
        given,
        hint: 'With connectionScope request the client opens for each request and closes after it; at start there is no request, so the connection cannot be eager.',
        fix: `Leave eager out of the options of the "${this.name}" connection (or set it false) and unset LLM_EAGER and LLM_<DRIVER>_EAGER, or use connectionScope process.`,
      },
    );
  }

  /** A timeout of the options, or its default; `undefined` when it is turned off (0). */
  private _timeoutOf(key: LlmTimeoutKey): number | undefined {
    const value = this.resolved()[key] ?? TIMEOUTS[key];
    return value === 0 ? undefined : value;
  }

  /**
   * Opens a connection left for its first call (`connections.start` left it idle); concurrent
   * first calls share one open. A connection not known to `connections` (no host) stays as it is.
   * @throws {BaseError} what its open throws, or `LlmUnavailableError` after shutdown.
   */
  private async _ensureOpen(connection: Connection | undefined): Promise<void> {
    if (connection !== undefined && !this.isConnected) {
      await connection.ensureOpen();
    }
  }

  /** `LLM_EAGER`, once the config is loaded. */
  private _areaSettings(): LlmAreaConfig | undefined {
    return config.isLoaded ? config.get(LlmAreaConfig) : undefined;
  }

  /** @throws {LlmUnavailableError} when the connection is not open. */
  private _nativeOf(op: string): N {
    const native = this._native;
    if (native === undefined) {
      throw new LlmUnavailableError({ llm: this.name, op, reason: 'not-connected' });
    }
    return native;
  }

  /**
   * Runs a call of the driver on the open client with a signal of the caller's signal and the
   * timeout of `key`, mapping its errors. The driver gets the timeout too, when it is on, for a
   * library that takes one; the race here stops the call in any case.
   * @throws {LlmUnavailableError} when the connection is not open.
   * @throws {LlmTimeoutError} when the call timed out.
   * @throws {LlmCancelledError} when the caller's signal aborted it.
   */
  private async _call<T>(
    op: string,
    given: AbortSignal | undefined,
    key: LlmTimeoutKey,
    call: (native: N, signal: AbortSignal, timeoutMs: number | undefined) => Promise<T>,
  ): Promise<T> {
    const native = this._nativeOf(op);
    const controller = new AbortController();
    const timeoutMs = this._timeoutOf(key);
    const timer =
      timeoutMs === undefined
        ? undefined
        : setTimeout(() => {
            controller.abort();
          }, timeoutMs);
    const signal =
      given === undefined ? controller.signal : AbortSignal.any([given, controller.signal]);
    try {
      return await this._raced(call(native, signal, timeoutMs), signal, op, given, timeoutMs);
    } catch (e) {
      const error = signal.aborted
        ? this._abortedError(op, given, timeoutMs)
        : this.mapError(e, op);
      // The library is given the same time: when its own timer runs out first, the timeout is still
      // this call's, with its time.
      throw error instanceof LlmTimeoutError &&
        timeoutMs !== undefined &&
        !('timeoutMs' in error.params) &&
        !('reason' in error.params)
        ? this._abortedError(op, given, timeoutMs)
        : error;
    } finally {
      clearTimeout(timer);
    }
  }

  /** The promise, or the error of the abort when the signal aborts first. */
  private async _raced<T>(
    work: Promise<T>,
    signal: AbortSignal,
    op: string,
    given: AbortSignal | undefined,
    timeoutMs: number | undefined,
  ): Promise<T> {
    if (signal.aborted) {
      work.catch(() => undefined);
      throw this._abortedError(op, given, timeoutMs);
    }
    let onAbort: (() => void) | undefined;
    const aborted = new Promise<never>((_, reject) => {
      onAbort = () => {
        reject(this._abortedError(op, given, timeoutMs));
      };
      signal.addEventListener('abort', onAbort, { once: true });
    });
    try {
      return await Promise.race([work, aborted]);
    } finally {
      if (onAbort !== undefined) {
        signal.removeEventListener('abort', onAbort);
      }
      work.catch(() => undefined);
    }
  }

  /**
   * The error of an aborted call: cancelled by the caller, or timed out. A timeout is
   * `LlmTimeoutError`, which does not mark an optional connection down: one slow call says nothing
   * of the provider.
   */
  private _abortedError(
    op: string,
    given: AbortSignal | undefined,
    timeoutMs: number | undefined,
  ): BaseError {
    return given?.aborted === true
      ? new LlmCancelledError({ llm: this.name, op })
      : new LlmTimeoutError({ llm: this.name, op, timeoutMs });
  }

  /** Runs an operation and measures it for `llmMetrics`: its count by result and its duration. */
  private async _measured<T>(op: LlmOperation, work: () => Promise<T>): Promise<T> {
    // The state of an optional connection: down, its operations fail at once (not the ping, which
    // tells whether it is back, nor the open of the host).
    const connection = op === 'connect' ? undefined : connections.find('llm', this.name);
    if (op !== 'ping') {
      connection?.assertUp();
    }
    const startedAt = performance.now();
    try {
      await this._ensureOpen(connection);
      const value = await work();
      llmMetrics.measured(this.name, op, 'ok', (performance.now() - startedAt) / 1000);
      connection?.report();
      return value;
    } catch (e) {
      connection?.report(e);
      llmMetrics.measured(this.name, op, 'error', (performance.now() - startedAt) / 1000);
      throw e;
    }
  }

  /**
   * When the provider's answer says to try again, in milliseconds: `retry-after-ms`, else
   * `Retry-After` in seconds or as an HTTP date. Read from the headers of the library's error
   * (`headers`, `rawResponse.headers`, `$response.headers`); `undefined` when none says.
   */
  private _retryAfterMsOf(e: unknown): number | undefined {
    if (typeof e !== 'object' || e === null) {
      return undefined;
    }
    const error = e as {
      headers?: unknown;
      rawResponse?: { headers?: unknown };
      $response?: { headers?: unknown };
    };
    const headers = error.headers ?? error.rawResponse?.headers ?? error.$response?.headers;
    if (typeof headers !== 'object' || headers === null) {
      return undefined;
    }
    const read = (key: string): string | undefined => {
      const value: unknown =
        typeof (headers as { get?: unknown }).get === 'function'
          ? (headers as { get(key: string): unknown }).get(key)
          : ((headers as Record<string, unknown>)[key] ??
            (headers as Record<string, unknown>)[key.toLowerCase()]);
      return typeof value === 'string' && value.trim() !== '' ? value.trim() : undefined;
    };
    const ms = Number(read('retry-after-ms'));
    if (Number.isFinite(ms) && ms >= 0) {
      return Math.ceil(ms);
    }
    const after = read('retry-after');
    if (after === undefined) {
      return undefined;
    }
    const seconds = Number(after);
    if (Number.isFinite(seconds) && seconds >= 0) {
      return Math.ceil(seconds * 1000);
    }
    const at = Date.parse(after);
    return Number.isNaN(at) ? undefined : Math.max(0, at - Date.now());
  }

  /** Whether a value is a price: input and output, numbers of at least 0. */
  private _isPrice(price: unknown): price is LlmPrice {
    if (typeof price !== 'object' || price === null) {
      return false;
    }
    const given = price as Record<string, unknown>;
    const isAmount = (v: unknown): boolean => typeof v === 'number' && Number.isFinite(v) && v >= 0;
    return (
      isAmount(given['input']) &&
      isAmount(given['output']) &&
      (given['cachedInput'] === undefined || isAmount(given['cachedInput'])) &&
      (given['cacheWrite'] === undefined || isAmount(given['cacheWrite']))
    );
  }

  /**
   * Runs one tool call, turning what it gave or threw into a result for the model. Arguments that
   * do not fit the zod schema of the tool become a failed result with the violations, so the
   * model can call again. A tool that throws is logged; the model gets only `TOOL_FAILED`, never
   * the error's message, which may hold data of the application (a query, a record, a key).
   */
  private async _runTool(
    call: LlmToolCall,
    handler: LlmToolHandler | undefined,
    signal: AbortSignal | undefined,
  ): Promise<LlmToolResultPart> {
    const base = { type: 'tool-result', id: call.id, name: call.name } as const;
    let input: unknown = call.input;
    const schema = handler?.parameters;
    if (schema instanceof z.ZodType) {
      try {
        input = validator.parse(schema, call.input);
      } catch (e) {
        return { ...base, output: this._violationsOf(e), isError: true };
      }
    }
    try {
      const value: unknown = await handler?.execute(input as Readonly<Record<string, unknown>>, {
        call,
        ...(signal === undefined ? {} : { signal }),
      });
      const output =
        typeof value === 'string' ? value : value === undefined ? '' : JSON.stringify(value);
      return { ...base, output };
    } catch (e) {
      log.error('A tool of the model failed', e, {
        llm: this.name,
        tool: call.name,
        call: call.id,
      });
      return { ...base, output: TOOL_FAILED, isError: true };
    }
  }

  /** The text of a failed validation for the model: every violation with its path. */
  private _violationsOf(e: unknown): string {
    if (!(e instanceof ValidationError)) {
      return 'The arguments are not valid.';
    }
    const lines = e.leaves.map((l) =>
      l instanceof RuleViolationError ? `${l.path}: ${l.message}` : l.message,
    );
    return `The arguments are not valid: ${lines.join('; ')}`;
  }

  /** Two usages added up; an optional count only when one of them has it. */
  private _usageSumOf(a: LlmUsage, b: LlmUsage): LlmUsage {
    const optional = ['cachedInputTokens', 'cacheWriteTokens', 'reasoningTokens', 'cost'] as const;
    const sum: Record<string, number> = {
      inputTokens: a.inputTokens + b.inputTokens,
      outputTokens: a.outputTokens + b.outputTokens,
    };
    for (const key of optional) {
      if (a[key] !== undefined || b[key] !== undefined) {
        sum[key] = (a[key] ?? 0) + (b[key] ?? 0);
      }
    }
    return sum as unknown as LlmUsage;
  }

  /**
   * The usage of a reply: its counts, the optional ones left out when 0, and the cost when the
   * model has a price (by the model that answered, else the one asked for).
   */
  private _replyUsageOf(reply: LlmReply, asked: string): LlmUsage {
    const given = reply.usage;
    const usage: Record<string, number> = {
      inputTokens: given.inputTokens,
      outputTokens: given.outputTokens,
    };
    for (const key of ['cachedInputTokens', 'cacheWriteTokens', 'reasoningTokens'] as const) {
      const value = given[key];
      if (value !== undefined && value > 0) {
        usage[key] = value;
      }
    }
    const prices = this.resolved().prices ?? {};
    const price = prices[reply.model] ?? prices[asked];
    if (price !== undefined) {
      const cached = given.cachedInputTokens ?? 0;
      const written = given.cacheWriteTokens ?? 0;
      const fresh = Math.max(0, given.inputTokens - cached - written);
      usage['cost'] =
        (fresh * price.input +
          cached * (price.cachedInput ?? price.input) +
          written * (price.cacheWrite ?? price.input) +
          given.outputTokens * price.output) /
        1_000_000;
    }
    return usage as unknown as LlmUsage;
  }

  /**
   * The answer of the model, with its text, its reasoning, its tool calls, its usage with the
   * cost, and its structured output, validated with the zod schema of the request.
   */
  private _responseOf(
    prompt: Omit<LlmPrompt, 'signal'>,
    reply: LlmReply,
    op: string,
    schema: LlmSchema | undefined,
  ): LlmChatResponse {
    const content = reply.content;
    const text = content
      .filter((p): p is LlmTextPart => p.type === 'text')
      .map((p) => p.text)
      .join('');
    const reasoning = content
      .filter((p): p is LlmReasoningPart => p.type === 'reasoning')
      .map((p) => p.text)
      .join('');
    const toolCalls = content
      .filter((p): p is LlmToolCallPart => p.type === 'tool-call')
      .map((p) => ({ id: p.id, name: p.name, input: p.input }));
    const usage = this._replyUsageOf(reply, prompt.model);
    llmMetrics.counted(this.name, reply.model, 'input', usage.inputTokens);
    llmMetrics.counted(this.name, reply.model, 'output', usage.outputTokens);
    llmMetrics.costed(this.name, reply.model, usage.cost ?? 0);
    const response: LlmChatResponse = {
      model: reply.model,
      message: { role: 'assistant', content },
      text,
      ...(reasoning === '' ? {} : { reasoning }),
      toolCalls,
      finish: reply.finish,
      usage,
    };
    // A refusal (`content-filter`) is no output: its text says why, `output` stays out.
    if (prompt.output === undefined || toolCalls.length > 0 || reply.finish === 'content-filter') {
      return response;
    }
    const params = { llm: this.name, op, model: reply.model, finish: reply.finish };
    let parsed: unknown;
    try {
      parsed = JSON.parse(this._jsonOf(text)) as unknown;
    } catch {
      // The SyntaxError quotes the answer, which may hold personal data: it is not kept.
      throw new LlmOutputError({ ...params, reason: 'not-json' });
    }
    try {
      return {
        ...response,
        output: schema instanceof z.ZodType ? validator.parse(schema, parsed) : parsed,
      };
    } catch (e) {
      throw LlmOutputError.from(e, { ...params, reason: 'not-of-schema' });
    }
  }

  /**
   * The JSON of a text, without a Markdown code fence some models wrap it in. Never a pattern over
   * the whole text: the model writes it, and one with much whitespace made it backtrack for minutes.
   */
  private _jsonOf(text: string): string {
    const whole = text.trim();
    if (whole.length < 2 * FENCE.length || !whole.startsWith(FENCE) || !whole.endsWith(FENCE)) {
      return text;
    }
    const inner = whole.slice(FENCE.length, -FENCE.length);
    return inner.startsWith('json') ? inner.slice('json'.length) : inner;
  }

  /**
   * Checks a chat request and fills in the defaults.
   * @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.no-model`.
   */
  private _promptOf(request: LlmChatRequest): Omit<LlmPrompt, 'signal'> {
    const model = request.model ?? this.resolved().model;
    if (model === undefined || model === '') {
      throw this._noModel('model');
    }
    const { messages, system, maxTokens, temperature, topP, output, reasoning, promptCache } =
      request;
    if (!Array.isArray(messages) || messages.length === 0) {
      throw this._invalid('messages is a non-empty array');
    }
    const list: readonly LlmMessage[] = messages;
    const prompted = list.map((m, index) => this._messageOf(m, index));
    if (prompted[0]?.role !== 'user') {
      throw this._invalid('the first message is from the user');
    }
    if (system !== undefined && typeof system !== 'string') {
      throw this._invalid('system is a text');
    }
    const tools = (request.tools ?? []).map((t) => this._toolOf(t));
    const names = new Set(tools.map((t) => t.name));
    if (names.size !== tools.length) {
      throw this._invalid('a tool name is given twice');
    }
    const toolChoice = request.toolChoice ?? (tools.length > 0 ? 'auto' : 'none');
    if (typeof toolChoice === 'string') {
      if (!(LlmToolModeItems as readonly string[]).includes(toolChoice)) {
        throw this._invalid(`unknown tool choice ${toolChoice}`);
      }
      if (toolChoice === 'required' && tools.length === 0) {
        throw this._invalid('a required tool call needs tools');
      }
    } else if (!names.has(toolChoice.name)) {
      throw this._invalid(`the tool choice ${toolChoice.name} is not one of the tools`);
    }
    const tokens = maxTokens ?? this.resolved().maxTokens;
    if (tokens !== undefined && (!Number.isInteger(tokens) || tokens < 1)) {
      throw this._invalid('maxTokens is a positive integer');
    }
    if (
      temperature !== undefined &&
      (!Number.isFinite(temperature) || temperature < 0 || temperature > 2)
    ) {
      throw this._invalid('temperature is a number from 0 to 2');
    }
    if (topP !== undefined && (!Number.isFinite(topP) || topP <= 0 || topP > 1)) {
      throw this._invalid('topP is a number above 0 up to 1');
    }
    const stop = request.stop ?? [];
    if (!Array.isArray(stop) || !stop.every((s) => typeof s === 'string' && s !== '')) {
      throw this._invalid('stop is an array of non-empty texts');
    }
    let spec: LlmPromptOutput | undefined;
    if (output !== undefined) {
      const outputName = output.name ?? 'output';
      if (!TOOL_NAME.test(outputName)) {
        throw this._invalid('the output name is letters, digits, _ and -, at most 64');
      }
      const schema = this._jsonSchemaOf(output.schema, 'the output schema');
      if (schema === undefined) {
        throw this._invalid('the output schema is an object schema');
      }
      spec = { name: outputName, schema };
    }
    if (reasoning !== undefined) {
      this._assertReasoning(reasoning);
    }
    if (promptCache !== undefined && typeof promptCache !== 'boolean') {
      throw this._invalid('promptCache is a boolean');
    }
    if (promptCache === true && !this.hasPromptCache) {
      throw this._unsupported(
        'prompt caching',
        'hasPromptCache',
        'Leave promptCache out on this connection, or send the chat to a driver that caches prompts (Anthropic, Bedrock, OpenAI, Google).',
      );
    }
    return {
      model,
      messages: prompted,
      tools,
      toolChoice,
      stop,
      promptCache: promptCache === true,
      ...(reasoning === undefined ? {} : { reasoning }),
      ...(system === undefined ? {} : { system }),
      ...(tokens === undefined ? {} : { maxTokens: tokens }),
      ...(temperature === undefined ? {} : { temperature }),
      ...(topP === undefined ? {} : { topP }),
      ...(spec === undefined ? {} : { output: spec }),
    };
  }

  /**
   * A message with its content as parts.
   * @throws {DeveloperError} `leyyo.llm.invalid-request`.
   */
  private _messageOf(message: LlmMessage, index: number): LlmPromptMessage {
    const at = `message ${String(index)}`;
    const role = (message as { role?: unknown }).role;
    if (!(LlmRoleItems as readonly unknown[]).includes(role)) {
      throw this._invalid(`${at} has an unknown role`);
    }
    const content: unknown = message.content;
    const parts: readonly unknown[] =
      typeof content === 'string' ? [{ type: 'text', text: content }] : (content as unknown[]);
    if (!Array.isArray(parts) || parts.length === 0) {
      throw this._invalid(`${at} has no content`);
    }
    const allowed: Readonly<Record<string, readonly string[]>> = {
      user: ['text', 'image', 'file', 'audio'],
      assistant: ['reasoning', 'text', 'tool-call'],
      tool: ['tool-result'],
    };
    for (const part of parts) {
      const type = (part as { type?: unknown } | null)?.type;
      if (typeof type !== 'string' || !(allowed[role as string] ?? []).includes(type)) {
        throw this._invalid(`${at} has a part the ${String(role)} does not send`);
      }
      this._assertPart(part as Record<string, unknown>, at);
    }
    return { role, content: parts } as LlmPromptMessage;
  }

  /** @throws {DeveloperError} `leyyo.llm.invalid-request`. */
  private _assertPart(part: Record<string, unknown>, at: string): void {
    const isText = (v: unknown): v is string => typeof v === 'string';
    switch (part['type']) {
      case 'text':
        if (!isText(part['text'])) {
          throw this._invalid(`${at} has a text part without text`);
        }
        return;
      case 'image': {
        const mediaType = part['mediaType'];
        if (
          mediaType !== undefined &&
          (!isText(mediaType) || !/^image\/[a-z0-9.+-]+$/.test(mediaType))
        ) {
          throw this._invalid(`${at} has an image whose media type is not an image type`);
        }
        if (part['url'] !== undefined) {
          if (part['data'] !== undefined || !this._isUrl(part['url'])) {
            throw this._invalid(
              `${at} has an image with an address that is not a URL, or data too`,
            );
          }
          if (!this.hasImageUrls) {
            throw this._unsupported(
              'images by URL',
              'hasImageUrls',
              'Download the image and send it inline: { type: "image", mediaType, data } with its bytes in base64.',
            );
          }
          return;
        }
        if (!isText(part['data']) || part['data'] === '' || mediaType === undefined) {
          throw this._invalid(`${at} has an image without base64 data or an image media type`);
        }
        return;
      }
      case 'file':
        this._assertFile(part, at);
        return;
      case 'audio':
        this._assertAudio(part, at);
        return;
      case 'reasoning':
        if (
          !isText(part['text']) ||
          (part['signature'] !== undefined && !isText(part['signature'])) ||
          (part['data'] !== undefined && !isText(part['data']))
        ) {
          throw this._invalid(`${at} has a reasoning part without text`);
        }
        return;
      case 'tool-call':
        if (
          !isText(part['id']) ||
          !isText(part['name']) ||
          typeof part['input'] !== 'object' ||
          part['input'] === null ||
          (part['signature'] !== undefined && !isText(part['signature']))
        ) {
          throw this._invalid(`${at} has a tool call without an id, a name or an input object`);
        }
        return;
      default:
        if (!isText(part['id']) || !isText(part['name']) || !isText(part['output'])) {
          throw this._invalid(`${at} has a tool result without an id, a name or an output text`);
        }
    }
  }

  /** @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.not-supported`. */
  private _assertFile(part: Record<string, unknown>, at: string): void {
    const { mediaType, data, url, name } = part;
    if (typeof mediaType !== 'string' || !MEDIA_TYPE.test(mediaType)) {
      throw this._invalid(`${at} has a file without a media type`);
    }
    if (name !== undefined && (typeof name !== 'string' || name === '')) {
      throw this._invalid(`${at} has a file whose name is not a text`);
    }
    if ((url === undefined) === (data === undefined)) {
      throw this._invalid(`${at} has a file without base64 data or a URL, or with both`);
    }
    if (url !== undefined && !this._isUrl(url)) {
      throw this._invalid(`${at} has a file whose address is not a URL`);
    }
    if (data !== undefined && (typeof data !== 'string' || data === '')) {
      throw this._invalid(`${at} has a file whose data is not base64 text`);
    }
    if (!this._takes(this.fileTypes, mediaType)) {
      throw this._unsupported(
        `files of ${mediaType}`,
        'fileTypes',
        `Send ${mediaType} files to a driver whose fileTypes has it (llm.fileTypes lists them), or turn the file into text first.`,
      );
    }
    if (url !== undefined && !this.hasFileUrls) {
      throw this._unsupported(
        'files by URL',
        'hasFileUrls',
        'Download the file and send it inline: { type: "file", mediaType, data } with its bytes in base64.',
      );
    }
  }

  /** @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.not-supported`. */
  private _assertAudio(part: Record<string, unknown>, at: string): void {
    const { mediaType, data, url } = part;
    if (typeof mediaType !== 'string' || !AUDIO_TYPE.test(mediaType)) {
      throw this._invalid(`${at} has a recording whose media type is not an audio type`);
    }
    if ((url === undefined) === (data === undefined)) {
      throw this._invalid(`${at} has a recording without base64 data or a URL, or with both`);
    }
    if (url !== undefined && !this._isUrl(url)) {
      throw this._invalid(`${at} has a recording whose address is not a URL`);
    }
    if (data !== undefined && (typeof data !== 'string' || data === '')) {
      throw this._invalid(`${at} has a recording whose data is not base64 text`);
    }
    if (!this._takes(this.audioTypes, mediaType)) {
      throw this._unsupported(
        `recordings of ${mediaType}`,
        'audioTypes',
        this.audioTypes.length === 0
          ? 'Send recordings to a driver that takes audio (llm.audioTypes lists the types), or transcribe the recording to text first.'
          : `Convert the recording to one of ${this.audioTypes.join(', ')} (llm.audioTypes), or transcribe it to text first.`,
      );
    }
    if (url !== undefined && !this.hasAudioUrls) {
      throw this._unsupported(
        'recordings by URL',
        'hasAudioUrls',
        'Download the recording and send it inline: { type: "audio", mediaType, data } with its bytes in base64.',
      );
    }
  }

  /** Whether a media type is one of the types; a type may end in a `*` wildcard. */
  private _takes(types: readonly string[], mediaType: string): boolean {
    return types.some(
      (t) =>
        t === mediaType ||
        t === '*/*' ||
        (t.endsWith('/*') && mediaType.startsWith(t.slice(0, -1))),
    );
  }

  /** Whether the value is an absolute URL of a scheme a provider may take. */
  private _isUrl(value: unknown): boolean {
    return (
      typeof value === 'string' &&
      URL.canParse(value) &&
      URL_SCHEMES.includes(new URL(value).protocol)
    );
  }

  /** @throws {DeveloperError} `leyyo.llm.invalid-request`, `leyyo.llm.not-supported`. */
  private _assertReasoning(reasoning: LlmReasoning): void {
    const given: unknown = reasoning;
    if (typeof given !== 'object' || given === null) {
      throw this._invalid('reasoning is an object');
    }
    const { effort, budgetTokens } = reasoning;
    if (effort !== undefined && !(LlmReasoningEffortItems as readonly string[]).includes(effort)) {
      throw this._invalid(`unknown reasoning effort ${effort}`);
    }
    if (
      budgetTokens !== undefined &&
      (!Number.isInteger(budgetTokens) || budgetTokens < MIN_BUDGET)
    ) {
      throw this._invalid(`reasoning.budgetTokens is an integer of at least ${String(MIN_BUDGET)}`);
    }
    if (effort !== undefined && budgetTokens !== undefined) {
      throw this._invalid('reasoning gives an effort or budgetTokens, not both');
    }
    if (!this.hasReasoning) {
      throw this._unsupported(
        'reasoning',
        'hasReasoning',
        'Leave reasoning out on this connection; a reasoning model of it may still reason on its own.',
      );
    }
    if (budgetTokens !== undefined && !this.hasReasoningBudget) {
      throw this._unsupported(
        'a reasoning budget',
        'hasReasoningBudget',
        "Give an effort instead: reasoning: { effort: 'high' }.",
      );
    }
  }

  /**
   * A tool without its code, its parameters as JSON Schema.
   * @throws {DeveloperError} `leyyo.llm.invalid-request`.
   */
  private _toolOf(tool: LlmTool): LlmPromptTool {
    if (!TOOL_NAME.test(tool.name)) {
      throw this._invalid('a tool name is letters, digits, _ and -, at most 64');
    }
    if (typeof tool.description !== 'string' || tool.description === '') {
      throw this._invalid(`the tool ${tool.name} has no description`);
    }
    if (tool.parameters === undefined) {
      return { name: tool.name, description: tool.description };
    }
    const parameters = this._jsonSchemaOf(
      tool.parameters,
      `the parameters of the tool ${tool.name}`,
    );
    if (parameters === undefined) {
      throw this._invalid(`the parameters of the tool ${tool.name} are not an object schema`);
    }
    return { name: tool.name, description: tool.description, parameters };
  }

  /**
   * The JSON Schema of a schema: a zod schema turned (its output shape, without `$schema`), a
   * JSON Schema as it is; `undefined` when it is not of an object.
   * @throws {DeveloperError} `leyyo.llm.invalid-request` for a zod schema JSON Schema cannot hold.
   */
  private _jsonSchemaOf(schema: LlmSchema, what: string): LlmJsonSchema | undefined {
    let json: unknown = schema;
    if (schema instanceof z.ZodType) {
      try {
        // A type JSON Schema cannot hold (a date, a bigint, a transform) fails rather than turn
        // into `{}`, which would let the model answer anything for it.
        const converted = z.toJSONSchema(schema, { unrepresentable: 'throw' });
        json = Object.fromEntries(Object.entries(converted).filter(([key]) => key !== '$schema'));
      } catch {
        throw this._invalid(`${what} is a zod schema JSON Schema cannot hold`);
      }
    }
    return this._isSchema(json) ? (json as LlmJsonSchema) : undefined;
  }

  /** Whether the value is a JSON Schema of an object. */
  private _isSchema(schema: unknown): boolean {
    return (
      typeof schema === 'object' &&
      schema !== null &&
      !Array.isArray(schema) &&
      (schema as Record<string, unknown>)['type'] === 'object'
    );
  }

  /**
   * The advice of the case goes into the message; `fix` stays one literal, so the error page of
   * the key has it.
   */
  private _unsupported(feature: string, flag: string, advice: string): DeveloperError {
    return new DeveloperError(
      'leyyo.llm.not-supported',
      `This LLM does not take ${feature}. ${advice}`,
      {
        llm: this.name,
        tech: this.tech,
        hint: `The ${this.tech} driver cannot pass ${feature} to its provider (${flag} of the connection says so), and the base refuses it rather than leave it out.`,
        fix: 'Leave the feature out of the request on this connection, or send the request to a driver that takes it (its flag on the LLM says so: hasPromptCache, hasImageUrls, fileTypes, audioTypes, hasReasoning, ...); the message names the way for the case.',
      },
    );
  }

  private _invalid(reason: string): DeveloperError {
    return new DeveloperError('leyyo.llm.invalid-request', `Invalid LLM request: ${reason}`, {
      llm: this.name,
      hint: 'A request is checked before it goes to the provider, so a malformed one fails here and costs no call.',
      fix: 'Correct the request as the message says; the fields and their ranges are in the JSDoc of LlmChatRequest, LlmRunRequest and LlmEmbedRequest of @leyyo/llm.',
    });
  }

  private _noModel(option: 'model' | 'embeddingModel' | 'rerankModel'): DeveloperError {
    const { work, key } = NO_MODEL[option];
    return new DeveloperError(
      'leyyo.llm.no-model',
      `The call names no model and the options give no ${option}`,
      {
        llm: this.name,
        hint: `Every ${work} runs on a model: the one the request names, else the ${option} of the connection's options.`,
        fix: `Set ${option} in the options or the config of the connection (LLM_{DRIVER}_${key}), or name it in the request: { model: '...', ... }.`,
      },
    );
  }
}
