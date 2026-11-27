import type * as OpenaiSdk from 'openai';

/**
 * The module of `openai`, loaded on its first use (when a connection opens): an application whose
 * connections never open never loads it.
 */
interface OpenaiLibrary {
  /** The module once it was loaded; `undefined` before. */
  readonly loaded: typeof OpenaiSdk | undefined;
  /** Loads `openai` once; a failed load is tried again by the next call. */
  load(): Promise<typeof OpenaiSdk>;
}

class OpenaiLibraryImpl implements OpenaiLibrary {
  private _module: Promise<typeof OpenaiSdk> | undefined;
  private _loaded: typeof OpenaiSdk | undefined;

  get loaded(): typeof OpenaiSdk | undefined {
    return this._loaded;
  }

  load(): Promise<typeof OpenaiSdk> {
    this._module ??= import('openai').then(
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

/** The module of `openai`, loaded on its first use. */
export const openaiLibrary: OpenaiLibrary = new OpenaiLibraryImpl();
