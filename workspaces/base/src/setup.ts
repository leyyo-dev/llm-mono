import {
  attachGuard,
  connections,
  DeveloperError,
  HookSet,
  sourceSettings,
  type ConfigClass,
  type ConfigRef,
  type HookTransport,
  type TransportHookOptions,
} from '@leyyo/core';
import { LLM_DEFAULT_NAME, type LlmBase, type LlmSettings } from './base.ts';
import type { LlmHook } from './hooks.ts';
import type { LlmOptions } from './options.ts';
import { llms, type LlmPoolImpl } from './pool.ts';

// The pool with the methods the package uses itself.
const modelPool = llms as LlmPoolImpl;

/**
 * Creates an LLM connection from where its settings come from, its name, `.native(...)` and its own
 * hooks (`.hook(...)`; `undefined` without them).
 */
export type LlmFactory<D extends LlmBase, O extends LlmOptions, C extends object, L> = (
  settings: LlmSettings<O, C>,
  name: string,
  native: L | undefined,
  hooks: HookSet<LlmHook> | undefined,
) => D;

/**
 * What only the packages of leyyo use of a setup (`nam.1.6`).
 * @internal
 */
export interface LlmSetupLeyyo<D extends LlmBase> {
  /**
   * Creates the connection without adding it to the pool, for a package that owns it: no
   * `attachGuard`, no name in `llms`; the package opens and closes it.
   * @throws {DeveloperError} `leyyo.llm.missing-options`, `leyyo.llm.no-config`,
   * `leyyo.llm.attached`.
   */
  build(): D;
}

/**
 * The setup of an LLM connection: `.configure(...)` (required), `.native(...)` (optional),
 * `.hook(...)` (optional, repeatable), `.attach()` (optional). Every other method is called at
 * most once; a setup is attached once, and one left without `.attach()` is attached at the start.
 * `L` is the type of the library's own options.
 */
export class LlmSetup<D extends LlmBase, O extends LlmOptions, C extends object = O, L = never> {
  private readonly _name: string;
  // Method syntax keeps the setup of a driver assignable to the setup of the driver it extends
  // (`LlmAzureOpenai` on `LlmOpenai`, `dsr.5.7`), whose library options differ.
  private readonly _factory: {
    create(
      settings: LlmSettings<O, C>,
      name: string,
      native: L | undefined,
      hooks: HookSet<LlmHook> | undefined,
    ): D;
  };
  private readonly _own: ConfigClass<C> | undefined;
  private _given: { readonly value: O | ConfigRef<C> } | undefined;
  private _native: { readonly value: L } | undefined;
  private _hooks: HookSet<LlmHook> | undefined;
  private _isUsed = false;
  private _isOptional = false;
  private _leyyo: LlmSetupLeyyo<D> | undefined;

  /**
   * Takes the name given to `create`, how the connection is made and the driver's own config class
   * (none for a driver without one).
   */
  constructor(
    name: string | undefined,
    create: LlmFactory<D, O, C, L>,
    own: ConfigClass<C> | undefined,
  ) {
    this._name = name ?? LLM_DEFAULT_NAME;
    this._factory = { create };
    this._own = own;
    attachGuard.check({
      kind: 'LLM connection',
      name: this._name,
      owner: '@leyyo/llm',
      skipCreator: true,
    });
    modelPool.track(this);
  }

  /**
   * The settings of the connection: its options (`{ apiKey, model }`), or its config, read at
   * bootstrap from the environment and the config files: the FQN token (`LLM_OPENAI_CONFIG`), the
   * config class, or an arrow returning it. A connection named other than `main` reads
   * `<PREFIX>_<NAME>_*` (`LLM_OPENAI_SUMMARY_API_KEY`).
   * @throws {DeveloperError} `leyyo.llm.repeated-option`, `leyyo.llm.attached`.
   */
  configure(value: O | ConfigRef<C>): this {
    this._assertOpen();
    this._assertOnce(this._given, 'configure');
    this._given = { value };
    return this;
  }

  /**
   * The library's own options, which no environment variable carries (a `fetch`, headers,
   * retries, credential providers). The options win over them; the driver says which.
   * @throws {DeveloperError} `leyyo.llm.repeated-option`, `leyyo.llm.attached`.
   */
  native(options: L): this {
    this._assertOpen();
    this._assertOnce(this._native, 'native');
    this._native = { value: options };
    return this;
  }

  /**
   * Makes the connection optional: the application starts without it. When it cannot open, or a
   * call finds the provider unavailable, it is logged once as down and tried again in the
   * background; its calls fail at once with `LlmUnavailableError` until it is back. Every
   * connection is required otherwise.
   * @throws {DeveloperError} `leyyo.llm.repeated-option`, `leyyo.llm.attached`.
   */
  optional(): this {
    this._assertOpen();
    this._assertOnce(this._isOptional ? true : undefined, 'optional');
    this._isOptional = true;
    connections.markOptional('llm', this._name);
    return this;
  }

  /**
   * Attaches a hook of this connection only (`docs/hooks.md` of leyyo/common-mono, section 1.1): an
   * `LlmHook`, or a transport that sends its events on `llm.opened` and `llm.closed`.
   * `options.digestKey` digests the secrets of the options; without it they are left out. The one
   * setup method that may be called several times: each call adds a hook. A connection with hooks
   * of its own sends only to them, not to those of `llms.hook(...)` or `sourceHooks.hook(...)`,
   * unless one of those was attached with `override: true`. Only the application attaches.
   * @throws {DeveloperError} `leyyo.core.pool.attach-in-construction`,
   * `leyyo.core.pool.attach-from-package` (`attachGuard`), `leyyo.llm.attached`.
   */
  hook(value: LlmHook | HookTransport, options?: TransportHookOptions): this {
    this._assertOpen();
    this._hooks ??= new HookSet<LlmHook>('llm', '@leyyo/llm');
    this._hooks.add(value, options);
    return this;
  }

  /**
   * Creates the connection and adds it to the pool; it opens at bootstrap.
   * @throws {DeveloperError} `leyyo.core.pool.attach-in-construction`,
   * `leyyo.core.pool.attach-from-package` (`attachGuard`), `leyyo.llm.missing-options` without
   * `.configure(...)`, `leyyo.llm.no-config`, `leyyo.llm.attached`,
   * `leyyo.llm.duplicate-name` and the checks of the connection.
   */
  attach(): D {
    this._assertOpen();
    attachGuard.check({
      kind: 'LLM connection',
      name: this._name,
      owner: '@leyyo/llm',
    });
    const model = this._build();
    modelPool.add(this, model);
    return model;
  }

  /**
   * The view of the setup for the packages of leyyo.
   * @internal
   */
  get $leyyo(): LlmSetupLeyyo<D> {
    this._leyyo ??= {
      build: () => {
        this._assertOpen();
        const model = this._build();
        modelPool.untrack(this);
        return model;
      },
    };
    return this._leyyo;
  }

  /** Creates the connection from what the setup was given. */
  private _build(): D {
    if (this._given === undefined) {
      throw new DeveloperError(
        'leyyo.llm.missing-options',
        'An LLM setup needs .configure(...) before .attach()',
        {
          name: this._name,
          method: 'configure',
          hint: 'A connection needs its settings: the options, or the config read from the environment at bootstrap.',
          fix: `Call .configure(...) on the "${this._name}" setup, e.g. LlmOpenai.named('${this._name}').configure(LLM_OPENAI_CONFIG), or .configure({ apiKey, model }) with options.`,
        },
      );
    }
    this._isUsed = true;
    const settings = sourceSettings.of(
      this._given.value,
      this._own,
      { area: 'llm', name: this._name },
      LLM_DEFAULT_NAME,
    );
    return this._factory.create(settings, this._name, this._native?.value, this._hooks);
  }

  private _assertOnce(value: unknown, method: string): void {
    if (value !== undefined) {
      throw new DeveloperError(
        'leyyo.llm.repeated-option',
        `.${method}() can be called once on an LLM setup`,
        {
          method,
          hint: `A setup has one .${method}(...); a second call would silently replace the first.`,
          fix: `Call .${method}(...) once on the "${this._name}" setup with everything it needs; for a second connection create another setup with another name.`,
        },
      );
    }
  }

  private _assertOpen(): void {
    if (this._isUsed) {
      throw new DeveloperError(
        'leyyo.llm.attached',
        'This LLM setup is already attached; create a new one',
        {
          name: this._name,
          hint: 'A setup creates one connection when it is attached; after that its methods no longer reach anything.',
          fix: "Call .configure(...), .native(...) and .hook(...) before .attach(), or let the start attach it; for another connection create a new setup: LlmOpenai.named('other-name').",
        },
      );
    }
  }
}
