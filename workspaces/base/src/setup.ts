import {
  attachGuard,
  type ConfigClass,
  type ConfigRef,
  connections,
  DeveloperError,
  HookSet,
  type HookTransport,
  setupChecks,
  sourceSettings,
  type TransportHookOptions,
} from '@leyyo/core';
import { LLM_DEFAULT_NAME, type LlmBase, type LlmSettings } from './base.ts';
import type { LlmHook } from './hooks.ts';
import type { LlmOptions } from './options.ts';
import { llms } from './pool.ts';

// The pool with the methods the package uses itself.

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
   * @throws {DeveloperError} `leyyo.llm.missing-options`, `leyyo.core.config.no-config`,
   * `leyyo.core.setup.attached`.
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
  private readonly _className: string;
  private _given: { readonly value: O | ConfigRef<C> } | undefined;
  private _native: { readonly value: L } | undefined;
  private _hooks: HookSet<LlmHook> | undefined;
  private _isUsed = false;
  private _isOptional = false;
  private _leyyo: LlmSetupLeyyo<D> | undefined;

  /**
   * Takes the name given to `create`, how the connection is made, the driver's own config class
   * (none for a driver without one) and the name of the driver's class (`LlmAnthropic`), which the
   * errors of the setup name in their fix.
   */
  constructor(
    name: string | undefined,
    create: LlmFactory<D, O, C, L>,
    own: ConfigClass<C> | undefined,
    className: string,
  ) {
    this._name = name ?? LLM_DEFAULT_NAME;
    this._factory = { create };
    this._own = own;
    this._className = className;
    attachGuard.check({
      kind: 'LLM connection',
      name: this._name,
      owner: '@leyyo/llm',
      skipCreator: true,
    });
    llms.$leyyo.track(this);
  }

  /**
   * The settings of the connection: its options (`{ apiKey, model }`), or its config, read at
   * bootstrap from the environment and the config files: the FQN token (`LLM_OPENAI_CONFIG`), the
   * config class, or an arrow returning it. A connection named other than `main` reads
   * `<PREFIX>_<NAME>_*` (`LLM_OPENAI_SUMMARY_API_KEY`).
   * @throws {DeveloperError} `leyyo.core.setup.repeated-option`, `leyyo.core.setup.attached`.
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
   * @throws {DeveloperError} `leyyo.core.setup.repeated-option`, `leyyo.core.setup.attached`.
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
   * @throws {DeveloperError} `leyyo.core.setup.repeated-option`, `leyyo.core.setup.attached`.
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
   * `leyyo.core.pool.attach-from-package` (`attachGuard`), `leyyo.core.setup.attached`.
   */
  hook(value: LlmHook | HookTransport, options?: TransportHookOptions): this {
    this._assertOpen();
    this._hooks ??= new HookSet<LlmHook>('llm', '@leyyo/llm');
    this._hooks.add(value, options);
    return this;
  }

  /**
   * Creates the connection and adds it to the pool; it opens on its first call, or at bootstrap when it is eager.
   * @throws {DeveloperError} `leyyo.core.pool.attach-in-construction`,
   * `leyyo.core.pool.attach-from-package` (`attachGuard`), `leyyo.llm.missing-options` without
   * `.configure(...)`, `leyyo.core.config.no-config`, `leyyo.core.setup.attached`,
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
    llms.$leyyo.add(this, model);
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
        llms.$leyyo.untrack(this);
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
          fix: `Call .configure(...) on the "${this._name}" setup, e.g. ${this._className}.named('${this._name}').configure(...) with its config token, or .configure({ apiKey, model }) with options.`,
        },
      );
    }
    const settings = sourceSettings.of(
      this._given.value,
      this._own,
      { area: 'llm', name: this._name },
      LLM_DEFAULT_NAME,
    );
    // Used only once built: a build that fails leaves the setup open, so the start reports
    // the real error, not `leyyo.core.setup.attached`.
    this._isUsed = true;
    return this._factory.create(settings, this._name, this._native?.value, this._hooks);
  }

  private _assertOnce(value: unknown, method: string): void {
    setupChecks.once(value, method, { area: 'llm', name: this._name, className: this._className });
  }

  private _assertOpen(): void {
    setupChecks.open(this._isUsed, { area: 'llm', name: this._name, className: this._className });
  }
}
