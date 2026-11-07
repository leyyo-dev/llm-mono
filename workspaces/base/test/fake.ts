import {
  LlmModel,
  LlmQuotaError,
  LlmSetup,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmPrompt,
  type LlmReply,
  type LlmSetupOptions,
} from '@leyyo/llm';

/** A fake native client: what was called, and what the next call gives or throws. */
export interface FakeClient {
  readonly calls: string[];
  readonly prompts: LlmPrompt[];
  /** The answers of the next calls; a text answer `ok` when empty. */
  readonly replies: LlmReply[];
  /** The next call fails with it. */
  next?: Error | undefined;
  /** Calls wait for it; it is passed the signal of the call. */
  hold?: ((signal: AbortSignal) => Promise<void>) | undefined;
  /** A stream gives these instead of the text of its reply. */
  deltas?: LlmDelta[] | undefined;
  /** The vectors of the next embedding. */
  vectors?: number[][] | undefined;
  isClosed: boolean;
}

/** An error of the fake library, with the kind the fake maps it by. */
export class FakeLibraryError extends Error {
  readonly kind: 'quota' | 'other';

  constructor(kind: 'quota' | 'other', message = '') {
    super(message);
    this.kind = kind;
  }
}

/** The options of the fake driver's own methods. */
export interface FakeOptions {
  readonly hasEmbeddings?: boolean;
}

/** Options a fake setup collects, by setup method. */
export interface FakeSetupOptions extends LlmSetupOptions {
  readonly fake?: FakeOptions;
  readonly other?: FakeOptions;
}

/** The setup of `FakeLlm`: `.fake(...)` or `.other(...)`, never both. */
export class FakeSetup extends LlmSetup<FakeLlm, FakeSetupOptions> {
  /** The fake's own options. */
  fake(options: FakeOptions): this {
    return this.set('fake', options);
  }

  /** The fake's second mode. */
  other(options: FakeOptions): this {
    return this.set('other', options);
  }
}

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
export class FakeLlm extends LlmModel<FakeClient> {
  override readonly hasEmbeddings: boolean;
  readonly options: Readonly<FakeSetupOptions>;
  /** `open` fails with it. */
  failOpen: Error | undefined;

  static create(name?: string): FakeSetup {
    return new FakeSetup(name, (o, n) => new FakeLlm(n, o), ['fake', 'other']);
  }

  protected constructor(name: string | undefined, options: Readonly<FakeSetupOptions>) {
    super('fake', name, options.llm);
    this.options = options;
    this.hasEmbeddings = (options.fake ?? options.other)?.hasEmbeddings ?? true;
  }

  protected open(): Promise<FakeClient> {
    if (this.failOpen !== undefined) {
      return Promise.reject(this.failOpen);
    }
    return Promise.resolve({ calls: [], prompts: [], replies: [], isClosed: false });
  }

  protected shut(native: FakeClient): Promise<void> {
    native.isClosed = true;
    return Promise.resolve();
  }

  protected async check(native: FakeClient): Promise<void> {
    await this._enter(native, 'check');
  }

  protected async complete(native: FakeClient, prompt: LlmPrompt): Promise<LlmReply> {
    await this._enter(native, 'complete', prompt);
    return native.replies.shift() ?? textReply('ok', prompt.model);
  }

  protected async *streamReply(native: FakeClient, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    await this._enter(native, 'stream', prompt);
    const reply = native.replies.shift() ?? textReply('ok', prompt.model);
    const deltas = native.deltas ?? [
      ...reply.content.flatMap((p) =>
        p.type === 'text' ? [{ type: 'text', text: p.text } as const] : [],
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

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    return e instanceof FakeLibraryError && e.kind === 'quota' ? LlmQuotaError : undefined;
  }

  private async _enter(native: FakeClient, call: string, prompt?: LlmPrompt): Promise<void> {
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
