import type * as GenaiSdk from '@google/genai';

/**
 * The module of `@google/genai`, loaded on its first use (when a connection opens): an application
 * whose connections never open never loads it.
 */
interface GoogleLibrary {
  /** The module once it was loaded; `undefined` before. */
  readonly loaded: typeof GenaiSdk | undefined;
  /** Loads `@google/genai` once; a failed load is tried again by the next call. */
  load(): Promise<typeof GenaiSdk>;
}

class GoogleLibraryImpl implements GoogleLibrary {
  private _module: Promise<typeof GenaiSdk> | undefined;
  private _loaded: typeof GenaiSdk | undefined;

  get loaded(): typeof GenaiSdk | undefined {
    return this._loaded;
  }

  load(): Promise<typeof GenaiSdk> {
    this._module ??= import('@google/genai').then(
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

/** The module of `@google/genai`, loaded on its first use. */
export const googleLibrary: GoogleLibrary = new GoogleLibraryImpl();
