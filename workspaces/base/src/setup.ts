import { attachGuard, DeveloperError } from '@leyyo/core';
import { LLM_DEFAULT_NAME, type LlmModel } from './model.ts';
import { llms, type LlmPoolImpl } from './pool.ts';

// The pool with the methods the package uses itself.
const modelPool = llms as LlmPoolImpl;

/** The options of `.llm(...)`, the same for every driver. */
export interface LlmOptions {
  /** The model of a chat that names none, e.g. `gpt-5-mini`. */
  readonly model?: string;
  /** The model of an embedding that names none, e.g. `text-embedding-3-small`. */
  readonly embeddingModel?: string;
  /** The most tokens an answer may have when the call gives no `maxTokens`. */
  readonly maxTokens?: number;
  /**
   * How long a call may take; it fails with `LlmUnavailableError` after that. A stream may wait
   * this long for each of its chunks.
   */
  readonly timeoutMs?: number;
}

/** Options a setup collects, by setup method; a driver adds its own methods'. */
export interface LlmSetupOptions {
  /** The options of `.llm(...)`. */
  readonly llm?: LlmOptions;
}

/** Creates the connection from the collected options; a driver passes a closure over its constructor. */
export type LlmFactory<M extends LlmModel, O extends LlmSetupOptions> = (
  options: Readonly<O>,
  name: string | undefined,
) => M;

/**
 * The setup of an LLM model: `.llm(...)`, the driver's own method, `.attach()`. Exactly one
 * of the driver's own methods is required, when the driver names any. Each method is called at
 * most once; a setup is attached once, and one never attached stops the start.
 */
export class LlmSetup<M extends LlmModel, O extends LlmSetupOptions> {
  private readonly _name: string | undefined;
  private readonly _create: LlmFactory<M, O>;
  private readonly _required: readonly (keyof O & string)[];
  private readonly _options: Partial<O> = {};
  private _isUsed = false;

  /**
   * Takes the name given to `create`, how the connection is made and the driver's methods of
   * which exactly one must be called (`['openai']`; none for `[]`).
   */
  constructor(
    name: string | undefined,
    create: LlmFactory<M, O>,
    required: readonly (keyof O & string)[],
  ) {
    this._name = name;
    this._create = create;
    this._required = required;
    modelPool.track(this);
  }

  /**
   * The Leyyo options, the same for every driver; optional.
   * @throws {DeveloperError} `leyyo.llm.repeated-option`, `leyyo.llm.attached`.
   */
  llm(options: LlmOptions): this {
    return this.set('llm', options);
  }

  /**
   * Creates the connection and adds it to the pool; it opens at bootstrap.
   * @throws {DeveloperError} `leyyo.core.pool.attach-in-construction`,
   * `leyyo.core.pool.attach-from-package` (`attachGuard`), `leyyo.llm.missing-options`
   * without one of the driver's methods, `leyyo.llm.conflicting-options` with more than one,
   * `leyyo.llm.attached`, `leyyo.llm.duplicate-name` and the checks of the connection.
   */
  attach(): M {
    this._assertOpen();
    const name = this._name ?? LLM_DEFAULT_NAME;
    attachGuard.check({ kind: 'LLM model', name, owner: '@leyyo/llm' });
    const given = this._required.filter((k) => Object.hasOwn(this._options, k));
    if (this._required.length > 0 && given.length === 0) {
      throw new DeveloperError(
        'leyyo.llm.missing-options',
        'An LLM setup needs the method of its driver before .attach()',
        { name, methods: this._required },
      );
    }
    if (given.length > 1) {
      throw new DeveloperError(
        'leyyo.llm.conflicting-options',
        'An LLM setup takes only one of the methods of its driver',
        { name, methods: given },
      );
    }
    this._isUsed = true;
    const model = this._create(this._options as O, this._name);
    modelPool.add(this, model);
    return model;
  }

  /**
   * Stores the options of one setup method.
   * @throws {DeveloperError} `leyyo.llm.repeated-option`, `leyyo.llm.attached`.
   */
  protected set<K extends keyof O>(key: K, value: O[K]): this {
    this._assertOpen();
    if (Object.hasOwn(this._options, key)) {
      throw new DeveloperError(
        'leyyo.llm.repeated-option',
        `.${String(key)}() can be called once on an LLM setup`,
        { method: String(key) },
      );
    }
    this._options[key] = value;
    return this;
  }

  private _assertOpen(): void {
    if (this._isUsed) {
      throw new DeveloperError(
        'leyyo.llm.attached',
        'This LLM setup is already attached; create a new one',
      );
    }
  }
}
