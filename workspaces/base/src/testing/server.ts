import { createServer, type IncomingHttpHeaders, type ServerResponse } from 'node:http';

/** A request the fake server got, with its JSON body (`{}` when empty). */
export interface FakeLlmRequest {
  readonly method: string;
  readonly path: string;
  readonly headers: IncomingHttpHeaders;
  readonly body: Record<string, unknown>;
}

/** Answers a request of the fake server. */
export type FakeLlmHandler = (request: FakeLlmRequest, response: ServerResponse) => void;

/** A local HTTP server that stands in for a provider's API in the tests of a driver. */
export interface FakeLlmServer {
  /** `http://127.0.0.1:<port>`, without a slash at the end. */
  readonly url: string;
  /** The requests, in order. */
  readonly requests: FakeLlmRequest[];
  /** Stops the server and drops its open connections; for `afterAll`. */
  close(): Promise<void>;
}

/**
 * Starts a fake provider on a free port of 127.0.0.1 (a new one for every call): every request is
 * read, kept in `requests` and handed to `handler` with its JSON body.
 */
export async function fakeLlmServer(handler: FakeLlmHandler): Promise<FakeLlmServer> {
  const requests: FakeLlmRequest[] = [];
  const server = createServer((request, response) => {
    let text = '';
    request.on('data', (chunk: Buffer) => {
      text += chunk.toString();
    });
    request.on('end', () => {
      const entry: FakeLlmRequest = {
        method: request.method ?? '',
        path: request.url ?? '',
        headers: request.headers,
        body: text === '' ? {} : (JSON.parse(text) as Record<string, unknown>),
      };
      requests.push(entry);
      handler(entry, response);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  const port = typeof address === 'object' && address !== null ? address.port : 0;
  return {
    url: `http://127.0.0.1:${String(port)}`,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.close(() => {
          resolve();
        });
        server.closeAllConnections();
      }),
  };
}
