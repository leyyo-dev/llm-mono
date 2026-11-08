import { DeveloperError } from '@leyyo/core';
import { LLM_DEFAULT_NAME, type LlmModel } from './model.ts';

/**
 * A class of LLM models, abstract ones included. Only its prototype and name are needed, so
 * classes with a protected constructor (every driver) fit too.
 */
export interface LlmModelClass<M extends LlmModel> {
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
  get(name?: string): LlmModel;
  /**
   * The connection of the name, typed by its class (`main` when no name is given).
   * @throws {DeveloperError} `leyyo.llm.not-found` when there is none, `leyyo.llm.wrong-class`
   * when it is of another class.
   */
  get<M extends LlmModel>(cls: LlmModelClass<M>, name?: string): M;
  /** The connection of the name, or `undefined`. */
  find(name?: string): LlmModel | undefined;
  /** Every connection, in the order they were attached. */
  list(): LlmModel[];
  /** Only for tests: forgets every connection and setup without closing them. */
  $testReset(): void;
}

/** The pool with the methods the package uses itself; not exported from the package. */
export class LlmPoolImpl implements LlmPool {
  private readonly _models = new Map<string, LlmModel>();
  private readonly _pending = new Set<object>();

  /** The connection of the name. */
  get(name?: string): LlmModel;
  /** The connection of the name, typed by its class. */
  get<M extends LlmModel>(cls: LlmModelClass<M>, name?: string): M;
  get<M extends LlmModel>(clsOrName?: string | LlmModelClass<M>, name?: string): LlmModel | M {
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

  find(name = LLM_DEFAULT_NAME): LlmModel | undefined {
    return this._models.get(name);
  }

  list(): LlmModel[] {
    return [...this._models.values()];
  }

  $testReset(): void {
    this._models.clear();
    this._pending.clear();
  }

  /** Remembers a setup until it is attached. */
  track(setup: object): void {
    this._pending.add(setup);
  }

  /**
   * Adds an attached connection.
   * @throws {DeveloperError} `leyyo.llm.duplicate-name`.
   */
  add(setup: object, model: LlmModel): void {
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
