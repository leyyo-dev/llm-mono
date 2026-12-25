import { DeveloperError } from '@leyyo/core';
import { LlmBase } from './base.ts';
import type { LlmEmbedded, LlmErrorClass } from './base.ts';
import { LlmHttpStatusError } from './llm-http-status.error.ts';
import { LlmProviderError } from './llm-provider.error.ts';
import { LlmUnavailableError } from './llm-unavailable.error.ts';
import type { LlmOptions, LlmTransport } from './options.ts';
import type { LlmCheck, LlmDelta, LlmEmbedding, LlmPrompt, LlmReply } from './types.ts';

/** The options of a driver on `LlmHttpBase`: those of every driver, the API key and the address. */
export interface LlmHttpOptions extends LlmOptions {
  /** The API key, sent as `Authorization: Bearer <key>`. */
  readonly apiKey?: string | undefined;
  /** The address of the API; the provider's own when missing. */
  readonly baseUrl?: string | undefined;
}

/** What `.native(...)` of a driver on `LlmHttpBase` takes; the options win over it. */
export interface LlmHttpLibrary {
  /** The address of the API. */
  readonly baseUrl?: string;
  /** Headers sent with every call (a proxy's, a tenant's); the API key's authorization wins. */
  readonly headers?: Readonly<Record<string, string>>;
  /** Replaces the global `fetch` (a proxy agent, a test). */
  readonly fetch?: typeof fetch;
}

/** The client of a driver on `LlmHttpBase`: where and how it calls. */
export interface LlmHttpClient {
  /** The address of the API, without a trailing `/`. */
  readonly baseUrl: string;
  /** The headers of every call. */
  readonly headers: Readonly<Record<string, string>>;
  /** The `fetch` it calls with. */
  readonly fetch: typeof fetch;
}

/**
 * The base of the drivers that call a JSON API with `fetch` and need no library: the embedding
 * and reranking providers (Cohere, Voyage, Jina). It opens a client of the address, the API key
 * and `.native(...)`, posts JSON with the call's signal (`post`), and maps an HTTP error status
 * through `statusClassOf` of the base (`LlmHttpStatusError` as the cause; `Retry-After` gives
 * `retryAfterMs`) and a failed connection to `LlmUnavailableError`. It does not chat
 * (`hasChat` is `false`) and makes no embeddings unless the driver overrides `embedTexts` and
 * `hasEmbeddings`. It sends every call once: `maxRetries` above 0 stops `connect`.
 */
export abstract class LlmHttpBase<O extends LlmHttpOptions = LlmHttpOptions> extends LlmBase<
  LlmHttpClient,
  O
> {
  override readonly hasChat: boolean = false;

  /** The address of the provider's API, when neither the options nor `.native(...)` give one. */
  protected abstract readonly defaultBaseUrl: string;

  /** The address the driver calls, for the transport policy of `@leyyo/core`. */
  protected override transportOf(options: O): readonly LlmTransport[] {
    const address = options.baseUrl ?? this.nativeOption('baseUrl');
    return typeof address === 'string' ? [{ address }] : [];
  }

  /** @throws {DeveloperError} `leyyo.llm.no-retries` for `maxRetries` above 0. */
  protected open(): Promise<LlmHttpClient> {
    const { apiKey, baseUrl, maxRetries } = this.resolved();
    if (maxRetries !== undefined && maxRetries > 0) {
      throw new DeveloperError('leyyo.llm.no-retries', `The ${this.tech} driver does not retry`, {
        llm: this.name,
        tech: this.tech,
        maxRetries,
        hint: `The ${this.tech} driver sends every call once; maxRetries above 0 would be a promise nobody keeps.`,
        fix: `Leave maxRetries out (or 0) on a ${this.tech} connection, and retry in the application where a failed call is worth it.`,
      });
    }
    const library = this.libraryOptionsOf<LlmHttpLibrary>(
      { baseUrl },
      { baseUrl: this.defaultBaseUrl },
    );
    return Promise.resolve({
      baseUrl: (library.baseUrl ?? this.defaultBaseUrl).replace(/\/+$/, ''),
      headers: {
        ...library.headers,
        'content-type': 'application/json',
        accept: 'application/json',
        ...(apiKey === undefined || apiKey === '' ? {} : { authorization: `Bearer ${apiKey}` }),
      },
      fetch: library.fetch ?? globalThis.fetch,
    });
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  /**
   * Embeds `ping` on the `embeddingModel`, else reranks one document on the `rerankModel`: the
   * provider has no free endpoint to check. Without either model nothing is called.
   */
  protected async check(native: LlmHttpClient, check: LlmCheck): Promise<void> {
    const { embeddingModel, rerankModel } = this.resolved();
    const call = {
      signal: check.signal,
      ...(check.timeoutMs === undefined ? {} : { timeoutMs: check.timeoutMs }),
    };
    if (this.hasEmbeddings && embeddingModel !== undefined && embeddingModel !== '') {
      await this.embedTexts(native, { ...call, model: embeddingModel, inputs: ['ping'] });
    } else if (this.hasRerank && rerankModel !== undefined && rerankModel !== '') {
      await this.rerankDocuments(native, {
        ...call,
        model: rerankModel,
        query: 'ping',
        documents: ['ping'],
      });
    }
  }

  /** Refuses: `hasChat` is `false`, so the base never calls it; a driver that chats overrides it. */
  // eslint-disable-next-line @typescript-eslint/no-unused-vars -- the base does not chat; a driver that chats overrides it
  protected complete(_native: LlmHttpClient, _prompt: LlmPrompt): Promise<LlmReply> {
    return Promise.reject(this.noChat());
  }

  /** Refuses: `hasChat` is `false`, so the base never calls it; a driver that chats overrides it. */
  // eslint-disable-next-line require-yield -- it only refuses
  protected async *streamReply(
    // eslint-disable-next-line @typescript-eslint/no-unused-vars -- the base does not chat; a driver that chats overrides it
    _native: LlmHttpClient,
    // eslint-disable-next-line @typescript-eslint/no-unused-vars -- the base does not chat; a driver that chats overrides it
    _prompt: LlmPrompt,
  ): AsyncIterable<LlmDelta> {
    await Promise.resolve();
    throw this.noChat();
  }

  /** Rejects with `noEmbeddings()`; a driver that embeds overrides it. */
  // eslint-disable-next-line @typescript-eslint/no-unused-vars -- the base embeds nothing; drivers override it
  protected embedTexts(_native: LlmHttpClient, _embedding: LlmEmbedding): Promise<LlmEmbedded> {
    return Promise.reject(this.noEmbeddings());
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (e instanceof LlmHttpStatusError) {
      const status = e.params['status'];
      return (
        (typeof status === 'number' ? this.statusClassOf(status) : undefined) ?? LlmProviderError
      );
    }
    // `fetch` rejects with a TypeError when it cannot connect.
    return e instanceof TypeError ? LlmUnavailableError : undefined;
  }

  /**
   * Posts `body` as JSON to `path` of the API and gives the JSON answer.
   * @throws {LlmHttpStatusError} for an error status, with the provider's message when it gave
   * one (`message`, `detail`, `error.message`).
   */
  protected async post<T>(
    native: LlmHttpClient,
    path: string,
    body: unknown,
    call: { readonly signal: AbortSignal },
  ): Promise<T> {
    const response = await this._send(native, path, body, call.signal);
    return (await response.json()) as T;
  }

  /**
   * Posts `body` as JSON to `path` and gives the JSON of every `data:` line of the server-sent
   * events of the answer, as they come; a `data: [DONE]` ends it. Cancelling the iteration
   * (`break`) cancels the body.
   * @yields {unknown} The JSON of each event.
   * @throws {LlmHttpStatusError} for an error status, as `post`.
   */
  protected async *postStream(
    native: LlmHttpClient,
    path: string,
    body: unknown,
    call: { readonly signal: AbortSignal },
  ): AsyncGenerator<unknown, void, undefined> {
    const response = await this._send(native, path, body, call.signal, 'text/event-stream');
    const reader = response.body?.pipeThrough(new TextDecoderStream()).getReader();
    if (reader === undefined) {
      return;
    }
    // The pieces of the line being read: a long one is joined once, never scanned again per chunk.
    let pieces: string[] = [];
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        const lines = value.split('\n');
        const rest = lines.pop() ?? '';
        for (const end of lines) {
          pieces.push(end);
          const line = pieces.join('');
          pieces = [];
          if (!line.startsWith('data:')) {
            continue;
          }
          const data = line.slice(5).trim();
          if (data === '[DONE]') {
            return;
          }
          if (data !== '') {
            yield JSON.parse(data) as unknown;
          }
        }
        if (rest !== '') {
          pieces.push(rest);
        }
      }
    } finally {
      await reader.cancel().catch(() => undefined);
    }
  }

  /** Sends the request; an error status becomes `LlmHttpStatusError`. */
  private async _send(
    native: LlmHttpClient,
    path: string,
    body: unknown,
    signal: AbortSignal,
    accept?: string,
  ): Promise<Response> {
    const response = await native.fetch(`${native.baseUrl}${path}`, {
      method: 'POST',
      headers: accept === undefined ? native.headers : { ...native.headers, accept },
      body: JSON.stringify(body),
      signal,
    });
    if (!response.ok) {
      const providerMessage = this._providerMessageOf(await response.text().catch(() => ''));
      const error = new LlmHttpStatusError({
        status: response.status,
        path,
        ...(providerMessage === undefined ? {} : { providerMessage }),
      });
      error.headers = response.headers;
      throw error;
    }
    return response;
  }

  /** The message of an error body: `message`, `detail` or `error.message`, else its text. */
  private _providerMessageOf(text: string): string | undefined {
    try {
      const parsed: unknown = JSON.parse(text);
      if (typeof parsed === 'object' && parsed !== null) {
        const { message, detail, error } = parsed as Record<string, unknown>;
        const nested =
          typeof error === 'object' && error !== null
            ? (error as Record<string, unknown>)['message']
            : error;
        const found = [message, detail, nested].find((v) => typeof v === 'string' && v !== '');
        if (typeof found === 'string') {
          return found.slice(0, 500);
        }
      }
    } catch {
      // Not JSON: the text itself.
    }
    return text === '' ? undefined : text.slice(0, 500);
  }
}
