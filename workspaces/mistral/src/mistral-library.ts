import type * as MistralSdk from '@mistralai/mistralai';
import type * as MistralErrors from '@mistralai/mistralai/models/errors';

/** The modules of `@mistralai/mistralai` the driver uses. */
interface MistralModules {
  /** `@mistralai/mistralai`: the client. */
  readonly sdk: typeof MistralSdk;
  /** `@mistralai/mistralai/models/errors`: the error classes. */
  readonly errors: typeof MistralErrors;
}

/**
 * The modules of `@mistralai/mistralai`, loaded on their first use (when a connection opens): an
 * application whose connections never open never loads them.
 */
interface MistralLibrary {
  /** The modules once they were loaded; `undefined` before. */
  readonly loaded: MistralModules | undefined;
  /** Loads the modules once; a failed load is tried again by the next call. */
  load(): Promise<MistralModules>;
}

class MistralLibraryImpl implements MistralLibrary {
  private _modules: Promise<MistralModules> | undefined;
  private _loaded: MistralModules | undefined;

  get loaded(): MistralModules | undefined {
    return this._loaded;
  }

  load(): Promise<MistralModules> {
    this._modules ??= Promise.all([
      import('@mistralai/mistralai'),
      import('@mistralai/mistralai/models/errors'),
    ]).then(
      ([sdk, errors]) => {
        this._loaded = { sdk, errors };
        return this._loaded;
      },
      (e: unknown) => {
        this._modules = undefined;
        throw e;
      },
    );
    return this._modules;
  }
}

/** The modules of `@mistralai/mistralai`, loaded on their first use. */
export const mistralLibrary: MistralLibrary = new MistralLibraryImpl();
