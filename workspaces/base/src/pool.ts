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
}

/** The pool with the methods the package uses itself; not exported from the package. */
export class LlmPoolImpl implements LlmPool {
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
      });
    }
    if (cls !== undefined && !Object.prototype.isPrototypeOf.call(cls.prototype, found)) {
      throw new DeveloperError(
        'leyyo.llm.wrong-class',
        'The LLM of this name is of another class',
        { name: given, expected: cls.name, actual: found.constructor.name },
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
  track(setup: object): void {
    this._pending.add(setup);
  }

  /** Forgets a setup that was built outside the pool (`LlmSetup.$leyyo.build()`). */
  untrack(setup: object): void {
    this._pending.delete(setup);
  }

  /**
   * Adds an attached connection.
   * @throws {DeveloperError} `leyyo.llm.duplicate-name`.
   */
  add(setup: object, model: LlmBase): void {
    this._pending.delete(setup);
    if (this._models.has(model.name)) {
      throw new DeveloperError(
        'leyyo.llm.duplicate-name',
        'An LLM of this name is already attached',
        { name: model.name },
      );
    }
    this._models.set(model.name, model);
  }

  /**
   * Stops the start when a setup was created and never attached.
   * @throws {DeveloperError} `leyyo.llm.not-attached`.
   */
  verify(): void {
    if (this._pending.size > 0) {
      throw new DeveloperError(
        'leyyo.llm.not-attached',
        'An LLM setup was created but never attached',
        { count: this._pending.size },
      );
    }
  }
}

/** The LLMs of the process: `llms.get('summary')`. */
export const llms: LlmPool = new LlmPoolImpl();

// Back to the start in a test: testResets.$testRun() of @leyyo/core.
testResets.register('leyyo.llm.llms', () => {
  llms.$testReset();
});
