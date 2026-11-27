import type * as BedrockSdk from '@aws-sdk/client-bedrock-runtime';

/**
 * The module of `@aws-sdk/client-bedrock-runtime`, loaded on its first use (when a connection opens): an application
 * whose connections never open never loads it.
 */
interface BedrockLibrary {
  /** The module once it was loaded; `undefined` before. */
  readonly loaded: typeof BedrockSdk | undefined;
  /** Loads `@aws-sdk/client-bedrock-runtime` once; a failed load is tried again by the next call. */
  load(): Promise<typeof BedrockSdk>;
}

class BedrockLibraryImpl implements BedrockLibrary {
  private _module: Promise<typeof BedrockSdk> | undefined;
  private _loaded: typeof BedrockSdk | undefined;

  get loaded(): typeof BedrockSdk | undefined {
    return this._loaded;
  }

  load(): Promise<typeof BedrockSdk> {
    this._module ??= import('@aws-sdk/client-bedrock-runtime').then(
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

/** The module of `@aws-sdk/client-bedrock-runtime`, loaded on its first use. */
export const bedrockLibrary: BedrockLibrary = new BedrockLibraryImpl();
