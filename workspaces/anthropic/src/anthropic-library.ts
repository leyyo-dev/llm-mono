import type * as AnthropicSdk from '@anthropic-ai/sdk';

/**
 * The module of `@anthropic-ai/sdk`, loaded on its first use (when a connection opens): an application
 * whose connections never open never loads it.
 */
interface AnthropicLibrary {
  /** The module once it was loaded; `undefined` before. */
  readonly loaded: typeof AnthropicSdk | undefined;
  /** Loads `@anthropic-ai/sdk` once; a failed load is tried again by the next call. */
  load(): Promise<typeof AnthropicSdk>;
}

class AnthropicLibraryImpl implements AnthropicLibrary {
  private _module: Promise<typeof AnthropicSdk> | undefined;
  private _loaded: typeof AnthropicSdk | undefined;

  get loaded(): typeof AnthropicSdk | undefined {
    return this._loaded;
  }

  load(): Promise<typeof AnthropicSdk> {
    this._module ??= import('@anthropic-ai/sdk').then(
      (m) => {
        this._loaded = m;
        return m;
      },
      (e: unknown) => {
        this._module = undefined;
        throw e;
      },
    );
    return this._module;
  }
}

/** The module of `@anthropic-ai/sdk`, loaded on its first use. */
export const anthropicLibrary: AnthropicLibrary = new AnthropicLibraryImpl();
