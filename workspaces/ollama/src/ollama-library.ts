import type * as OllamaSdk from 'ollama';

/**
 * The module of `ollama`, loaded on its first use (when a connection opens): an application
 * whose connections never open never loads it.
 */
interface OllamaLibrary {
  /** The module once it was loaded; `undefined` before. */
  readonly loaded: typeof OllamaSdk | undefined;
  /** Loads `ollama` once; a failed load is tried again by the next call. */
  load(): Promise<typeof OllamaSdk>;
}

class OllamaLibraryImpl implements OllamaLibrary {
  private _module: Promise<typeof OllamaSdk> | undefined;
  private _loaded: typeof OllamaSdk | undefined;

  get loaded(): typeof OllamaSdk | undefined {
    return this._loaded;
  }

  load(): Promise<typeof OllamaSdk> {
    this._module ??= import('ollama').then(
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

/** The module of `ollama`, loaded on its first use. */
export const ollamaLibrary: OllamaLibrary = new OllamaLibraryImpl();
