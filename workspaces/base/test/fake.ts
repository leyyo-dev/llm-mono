import type { HookSet } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmQuotaError,
  LlmSetup,
  LlmUnavailableError,
  type LlmOptions,
  type LlmSettings,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmCheck,
  type LlmHook,
  type LlmPrompt,
  type LlmReasoning,
  type LlmReply,
  type LlmReranked,
  type LlmReranking,
  type LlmToolCallPart,
} from '@leyyo/llm';

/** A fake native client: what was called, and what the next call gives or throws. */
export interface FakeClient {
  readonly calls: string[];
  readonly prompts: LlmPrompt[];
  /** What the health checks were given. */
  readonly checks: LlmCheck[];
  /** The answers of the next calls; a text answer `ok` when empty. */
  readonly replies: LlmReply[];
  /** The next call fails with it. */
  next?: Error | undefined;
  /** Calls (and health checks) wait for it; it is passed the signal of the call. */
  hold?: ((signal: AbortSignal) => Promise<void>) | undefined;
  /** A stream gives these instead of the text of its reply. */
  deltas?: LlmDelta[] | undefined;
  /** The vectors of the next embedding. */
  vectors?: number[][] | undefined;
  /** The scores of the next reranking, by index; every document scores its length otherwise. */
  ranks?: { index: number; score: number }[] | undefined;
  /** What the rerankings were given. */
  readonly rerankings?: LlmReranking[];
  /** The next answer calls the tool `add` with these raw arguments, read by `toolCallOf`. */
  rawArgs?: unknown;
  isClosed: boolean;
}

/** The kinds of the fake library's errors. */
type FakeKind = 'quota' | 'unavailable' | 'auth' | 'other';

/** An error of the fake library, with the kind the fake maps it by. */
export type FakeLibraryError = Error & { readonly fakeKind: FakeKind };

/** A new error of the fake library (tests may create native errors, never extend them). */
export function fakeLibraryError(kind: FakeKind, message = ''): FakeLibraryError {
  return Object.assign(new Error(message), { fakeKind: kind });
}

/** Whether `e` is an error of the fake library. */
function isFakeLibraryError(e: unknown): e is FakeLibraryError {
  return e instanceof Error && 'fakeKind' in e;
}

/** The options of the fake driver. */
export interface FakeOptions extends LlmOptions {
  readonly hasEmbeddings?: boolean;
  readonly hasRerank?: boolean;
  readonly hasChat?: boolean;
  /** What the fake provider takes beyond text; nothing when not given. */
  readonly takes?: {
    readonly imageUrls?: boolean;
    readonly fileTypes?: readonly string[];
    readonly fileUrls?: boolean;
    readonly audioTypes?: readonly string[];
    readonly audioUrls?: boolean;
    readonly reasoning?: boolean;
    readonly budget?: boolean;
    readonly cache?: boolean;
  };
}

/** What `.native(...)` of the fake takes. */
export interface FakeLibraryOptions {
  readonly label?: string;
  readonly model?: string;
}

/** The setup of `FakeLlm`. */
export class FakeSetup extends LlmSetup<FakeLlm, FakeOptions, FakeOptions, FakeLibraryOptions> {}

/** A text answer. */
export function textReply(text: string, model = 'fake-1'): LlmReply {
  return {
    model,
    content: [{ type: 'text', text }],
    finish: 'stop',
    usage: { inputTokens: 3, outputTokens: 1 },
  };
}

/** An LLM driver over the fake client, for the tests of the base. */
export class FakeLlm extends LlmBase<FakeClient, FakeOptions> {
  override readonly hasEmbeddings: boolean;
  override readonly hasRerank: boolean;
  override readonly hasChat: boolean;
  /** `open` fails with it. */
  failOpen: Error | undefined;
  /** The error `shut` rejects with, when set. */
  failClose: Error | undefined;
  /** When set, the open client's provider does not answer, as after a network cut. */
  isDropped = false;

  /** `toolCallOf` of the base, for its tests. */
  callOf(id: string, name: string, args: unknown, signature?: string): LlmToolCallPart {
    return this.toolCallOf(id, name, args, signature);
  }

  static create(name?: string): FakeSetup {
    return new FakeSetup(
      name,
      (settings, n, library, hooks) => new FakeLlm(n, settings, library, hooks),
      undefined,
      'FakeLlm',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<FakeOptions, FakeOptions>,
    library: FakeLibraryOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('fake', name, settings, library, hooks);
    const options = 'options' in settings ? settings.options : undefined;
    this.hasEmbeddings = options?.hasEmbeddings ?? true;
    this.hasRerank = options?.hasRerank ?? false;
    this.hasChat = options?.hasChat ?? true;
  }

  override get hasImageUrls(): boolean {
    return this.resolved().takes?.imageUrls ?? false;
  }

  override get fileTypes(): readonly string[] {
    return this.resolved().takes?.fileTypes ?? [];
  }

  override get hasFileUrls(): boolean {
    return this.resolved().takes?.fileUrls ?? false;
  }

  override get audioTypes(): readonly string[] {
    return this.resolved().takes?.audioTypes ?? [];
  }

  override get hasAudioUrls(): boolean {
    return this.resolved().takes?.audioUrls ?? false;
  }

  override get hasReasoning(): boolean {
    return this.resolved().takes?.reasoning ?? false;
  }

  override get hasReasoningBudget(): boolean {
    return this.resolved().takes?.budget ?? false;
  }

  override get hasPromptCache(): boolean {
    return this.resolved().takes?.cache ?? false;
  }

  /** The budget the fake provider would get for a reasoning request. */
  budgetFor(reasoning: LlmReasoning): number {
    return this.budgetOf(reasoning);
  }

  /** What the library would be given: `.native(...)` with the options over it. */
  libraryOptions(): FakeLibraryOptions {
    return this.libraryOptionsOf<FakeLibraryOptions>({ model: this.model }, { label: 'default' });
  }

  /** How many clients `open` made. */
  opens = 0;
  /** `open` waits for it, when set. */
  openHold: Promise<void> | undefined;
  /** Every client `open` gave, in order. */
  readonly openedClients: FakeClient[] = [];

  protected async open(): Promise<FakeClient> {
    if (this.openHold !== undefined) {
      await this.openHold;
    }
    if (this.failOpen !== undefined) {
      throw this.failOpen;
    }
    this.opens++;
    const client: FakeClient = {
      calls: [],
      prompts: [],
      checks: [],
      replies: [],
      rerankings: [],
      isClosed: false,
    };
    this.openedClients.push(client);
    return client;
  }

  protected shut(native: FakeClient): Promise<void> {
    native.isClosed = true;
    return this.failClose === undefined ? Promise.resolve() : Promise.reject(this.failClose);
  }

  protected async check(native: FakeClient, check: LlmCheck): Promise<void> {
    native.checks.push(check);
    if (native.hold !== undefined) {
      await native.hold(check.signal);
    }
    await this._enter(native, 'check');
  }

  protected async complete(native: FakeClient, prompt: LlmPrompt): Promise<LlmReply> {
    await this._enter(native, 'complete', prompt);
    if ('rawArgs' in native) {
      const args: unknown = native.rawArgs;
      delete native.rawArgs;
      return {
        model: prompt.model,
        content: [this.toolCallOf('c0', 'add', args)],
        finish: 'tool-calls',
        usage: { inputTokens: 1, outputTokens: 1 },
      };
    }
    return native.replies.shift() ?? textReply('ok', prompt.model);
  }

  protected async *streamReply(native: FakeClient, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    await this._enter(native, 'stream', prompt);
    const reply = native.replies.shift() ?? textReply('ok', prompt.model);
    const deltas = native.deltas ?? [
      ...reply.content.flatMap((p) =>
        p.type === 'tool-call' ? [] : [{ type: p.type, text: p.text } as const],
      ),
      { type: 'reply', reply } as const,
    ];
    for (const delta of deltas) {
      if (native.hold !== undefined) {
        await native.hold(prompt.signal);
      }
      yield delta;
    }
  }

  protected override async embedTexts(
    native: FakeClient,
    embedding: LlmEmbedding,
  ): Promise<LlmEmbedded> {
    await this._enter(native, `embed ${embedding.model}`);
    const vectors = native.vectors ?? embedding.inputs.map(() => [1, 0]);
    native.vectors = undefined;
    return { model: embedding.model, vectors, inputTokens: embedding.inputs.length };
  }

  protected override async rerankDocuments(
    native: FakeClient,
    reranking: LlmReranking,
  ): Promise<LlmReranked> {
    await this._enter(native, `rerank ${reranking.model}`);
    native.rerankings?.push(reranking);
    const results =
      native.ranks ?? reranking.documents.map((d, index) => ({ index, score: d.length }));
    native.ranks = undefined;
    return { model: reranking.model, results, inputTokens: 7 };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (!isFakeLibraryError(e)) {
      return undefined;
    }
    return e.fakeKind === 'quota'
      ? LlmQuotaError
      : e.fakeKind === 'unavailable'
        ? LlmUnavailableError
        : e.fakeKind === 'auth'
          ? LlmAuthenticationError
          : undefined;
  }

  private async _enter(native: FakeClient, call: string, prompt?: LlmPrompt): Promise<void> {
    if (this.isDropped) {
      throw fakeLibraryError('unavailable', 'dropped');
    }
    native.calls.push(call);
    if (prompt !== undefined) {
      native.prompts.push(prompt);
    }
    if (native.hold !== undefined && prompt !== undefined && call !== 'stream') {
      await native.hold(prompt.signal);
    }
    const next = native.next;
    if (next !== undefined) {
      native.next = undefined;
      throw next;
    }
  }
}

/** Another driver class, for the class checks of the pool. */
export class OtherLlm extends FakeLlm {}
