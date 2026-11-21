import { DeveloperError, type HookAddOptions, type HookTransport, testResets } from '@leyyo/core';
import { LLM_DEFAULT_NAME, type LlmBase } from './base.ts';
import { llmHooks, type LlmHook } from './hooks.ts';

/**
 * A class of LLM connections, abstract ones included. Only its prototype and name are needed, so
 * classes with a protected constructor (every driver) fit too.
 */
export interface LlmBaseClass<M extends LlmBase> {
  /** The prototype every connection of the class has. */
  readonly prototype: M;
  /** The class name, for messages. */
  readonly name: string;
}

/** The LLMs of the process, by name. */
export interface LlmPool {
  /**
   * The connection of the name (`main` when none is given).
   * @throws {DeveloperError} `leyyo.llm.not-found` when there is none.
   */
  get(name?: string): LlmBase;
  /**
   * The connection of the name, typed by its class (`main` when no name is given).
   * @throws {DeveloperError} `leyyo.llm.not-found` when there is none, `leyyo.llm.wrong-class`
   * when it is of another class.
   */
  get<M extends LlmBase>(cls: LlmBaseClass<M>, name?: string): M;
  /** The connection of the name, or `undefined`. */
  find(name?: string): LlmBase | undefined;
  /** Every connection, in the order they were attached. */
  list(): LlmBase[];
  /**
   * Attaches a hook that is told when a connection opens and closes (`docs/hooks.md` of
   * leyyo/common-mono): an `LlmHook`, or a transport that sends its events on `llm.opened` and
   * `llm.closed`. `options.digestKey` digests the secrets of the options (the API keys); without it
   * they are left out. It reaches every LLM connection without hooks of its own (`.hook(...)` of its
   * setup); with `options.override` also those, and their own hooks are skipped (section 1.1). Only
   * the application attaches.
   * @throws {DeveloperError} `leyyo.core.pool.attach-in-construction`,
   * `leyyo.core.pool.attach-from-package`.
   */
  hook(hookOrTransport: LlmHook | HookTransport, options?: HookAddOptions): void;
  /** Only for tests: forgets every connection, setup and hook without closing them. */
  $testReset(): void;
  /**
   * Members only leyyo packages use.
   * @internal
   */
  readonly $leyyo: LlmPoolLeyyo;
}

/**
 * The members of `LlmPool` only leyyo packages use: its `$leyyo` view.
 * @internal
 */
interface LlmPoolLeyyo {
  /** Remembers a setup until it is attached. */
  track(setup: object): void;

  /** Forgets a setup that was built outside the pool (`LlmSetup.$leyyo.build()`). */
  untrack(setup: object): void;

  /**
   * Adds an attached connection.
   * @throws {DeveloperError} `leyyo.llm.duplicate-name`.
   */
  add(setup: object, model: LlmBase): void;

  /**
   * Attaches every setup left without `.attach()`, in the order they were created; the host calls
   * it before it opens the connections.
   */
  verify(): void;
}

/** The pool with the methods the package uses itself; not exported from the package. */
class LlmPoolImpl implements LlmPool {
  private _view: LlmPoolLeyyo | undefined;

  /**
   * Members only leyyo packages use.
   * @internal
   */
  get $leyyo(): LlmPoolLeyyo {
    this._view ??= {
      track: (setup) => {
        this._track(setup);
      },
      untrack: (setup) => {
        this._untrack(setup);
      },
      add: (setup, model) => {
        this._add(setup, model);
      },
      verify: () => {
        this._verify();
      },
    };
    return this._view;
  }

  private readonly _models = new Map<string, LlmBase>();
  private readonly _pending = new Set<object>();

  /** The connection of the name. */
  get(name?: string): LlmBase;
  /** The connection of the name, typed by its class. */
  get<M extends LlmBase>(cls: LlmBaseClass<M>, name?: string): M;
  get<M extends LlmBase>(clsOrName?: string | LlmBaseClass<M>, name?: string): LlmBase | M {
    const cls = typeof clsOrName === 'string' ? undefined : clsOrName;
    const given = (typeof clsOrName === 'string' ? clsOrName : name) ?? LLM_DEFAULT_NAME;
    const found = this._models.get(given);
    if (found === undefined) {
      throw new DeveloperError('leyyo.llm.not-found', 'No LLM of this name', {
        name: given,
        hint: 'llms.get finds only the connections set up by the application; each name is set up once, main when none is given.',
        fix: `Set the connection up at start, e.g. LlmOpenai.named('${given}').configure(LLM_OPENAI_CONFIG), or get one of the names that exist (llms.list()); use llms.find(name) when it may be missing.`,
      });
    }
    if (cls !== undefined && !Object.prototype.isPrototypeOf.call(cls.prototype, found)) {
      throw new DeveloperError(
        'leyyo.llm.wrong-class',
        'The LLM of this name is of another class',
        {
          name: given,
          expected: cls.name,
          actual: found.constructor.name,
          hint: `llms.get(${cls.name}, name) checks the class of the connection, and "${given}" was set up with ${found.constructor.name}.`,
          fix: `Ask for the class it was set up with, llms.get(${found.constructor.name}, '${given}'), or llms.get('${given}') for an LlmBase; or set "${given}" up with ${cls.name}.`,
        },
      );
    }
    return found;
  }

  find(name = LLM_DEFAULT_NAME): LlmBase | undefined {
    return this._models.get(name);
  }

  list(): LlmBase[] {
    return [...this._models.values()];
  }

  hook(hookOrTransport: LlmHook | HookTransport, options?: HookAddOptions): void {
    llmHooks.add(hookOrTransport, options);
  }

  $testReset(): void {
    this._models.clear();
    this._pending.clear();
    llmHooks.$testReset();
  }

  /** Remembers a setup until it is attached. */
  private _track(setup: object): void {
    this._pending.add(setup);
  }

  /** Forgets a setup that was built outside the pool (`LlmSetup.$leyyo.build()`). */
  private _untrack(setup: object): void {
    this._pending.delete(setup);
  }

  /**
   * Adds an attached connection.
   * @throws {DeveloperError} `leyyo.llm.duplicate-name`.
   */
  private _add(setup: object, model: LlmBase): void {
    this._pending.delete(setup);
    if (this._models.has(model.name)) {
      throw new DeveloperError(
        'leyyo.llm.duplicate-name',
        'An LLM of this name is already attached',
        {
          name: model.name,
          hint: 'A connection is found by its name (llms.get, @InjectLlm), so each name is set up once in the process.',
          fix: `Set "${model.name}" up in one place, or give the second connection another name: LlmOpenai.named('other-name').configure(...).`,
        },
      );
    }
    this._models.set(model.name, model);
  }

  /**
   * Attaches every setup left without `.attach()`, in the order they were created; the host calls
   * it before it opens the connections.
   */
  private _verify(): void {
    for (const setup of [...this._pending]) {
      (setup as { attach(): unknown }).attach();
    }
  }
}

/** The LLMs of the process: `llms.get('summary')`. */
export const llms: LlmPool = new LlmPoolImpl();

// Back to the start in a test: testResets.$testRun() of @leyyo/core.
testResets.register('leyyo.llm.llms', () => {
  llms.$testReset();
});
