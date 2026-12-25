import { createServer, type ServerResponse } from 'node:http';
import { createServer as createHttp2Server } from 'node:http2';
import type { AddressInfo } from 'node:net';
import { setTimeout as delay } from 'node:timers/promises';
import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { testMatch, testTool } from '@leyyo/core/testing';
import {
  LlmCancelledError,
  LlmProviderError,
  LlmQuotaError,
  llms,
  type LlmBase,
  type LlmChatRequest,
  type LlmChatResponse,
} from '@leyyo/llm';

/** What the resilience suite needs to stand in for the provider of a driver. */
export interface LlmResilienceTarget {
  /**
   * Creates an attached, unopened connection to the fake provider at `baseUrl`, with this
   * `streamIdleTimeoutMs` and without retries of its library.
   */
  readonly attach: (name: string, baseUrl: string, streamIdleTimeoutMs: number) => LlmBase;
  /** The media type of a streamed answer. */
  readonly contentType: string;
  /**
   * The streamed answer that calls `get_weather` with `{"city":"Paris"}`, each message as the
   * provider sends it: what comes before the input, the input in the given pieces of JSON (a
   * provider that sends it whole sends a message without text per piece) and the end.
   */
  readonly toolCall: (pieces: readonly string[]) => readonly (string | Uint8Array)[];
  /** The headers of an answer 429, where the library reads the error from them. */
  readonly quotaHeaders?: Readonly<Record<string, string>>;
  /** Whether the library speaks HTTP/2 to the provider. */
  readonly isHttp2?: boolean;
}

/** The time without an event the connections allow, and the time between two events. */
const IDLE_MS = 400;
const EVERY_MS = 80;

/** `{"city":"Paris"}` in more pieces than `IDLE_MS` holds events. */
const PIECES = ['{', '"ci', 'ty"', ':', '"', 'P', 'a', 'r', 'i', 's"', '}'];

const ASK: LlmChatRequest = {
  messages: [{ role: 'user', content: 'What is the weather in Paris?' }],
  tools: [
    {
      name: 'get_weather',
      description: 'The weather of a city',
      parameters: { type: 'object', properties: { city: { type: 'string' } } },
    },
  ],
};

/**
 * What a driver must do when its provider is slow, cut off, over its quota or left by the caller,
 * on a fake provider in the process, so it runs without an account:
 * `llmResilienceSuite({ attach, contentType, toolCall })`. `llmSuite` shows the good answers of the
 * real provider only.
 */
export function llmResilienceSuite(target: LlmResilienceTarget): void {
  const closers: (() => Promise<void>)[] = [];

  afterEach(async () => {
    for (const close of closers.splice(0).reverse()) {
      await close();
    }
    llms.$testReset();
  });

  /** An open connection to a provider that answers a chat with `answer`. */
  const opened = async (
    answer: (response: ServerResponse) => void | Promise<void>,
  ): Promise<LlmBase> => {
    const handle = (request: { resume(): unknown }, response: ServerResponse): void => {
      request.resume();
      void answer(response);
    };
    const server =
      target.isHttp2 === true
        ? // The compatibility API answers with the same calls.
          createHttp2Server((request, response) => {
            handle(request, response as unknown as ServerResponse);
          })
        : createServer(handle);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    closers.push(async () => {
      const closed = new Promise((resolve) => server.close(resolve));
      if ('closeAllConnections' in server) {
        server.closeAllConnections();
      }
      await closed;
    });
    const url = `http://127.0.0.1:${String((server.address() as AddressInfo).port)}`;
    const llm = target.attach('resilience', url, IDLE_MS);
    await llm.connect();
    closers.push(() => llm.close());
    return llm;
  };

  /** Reads a stream to its end; the whole answer. */
  const read = async (llm: LlmBase, signal?: AbortSignal): Promise<LlmChatResponse | undefined> => {
    let done: LlmChatResponse | undefined;
    for await (const chunk of llm.stream({ ...ASK, ...(signal === undefined ? {} : { signal }) })) {
      if (chunk.type === 'done') {
        done = chunk.response;
      } else {
        assert.notEqual(chunk.text, '', 'an event without text gives the caller no chunk');
      }
    }
    return done;
  };

  describe('a provider that is slow, cut off, over its quota or left', () => {
    test('[llm-t384] a stream whose events keep coming is not idle, also while they only bring the input of a tool', async () => {
      const llm = await opened(async (response) => {
        response.writeHead(200, { 'content-type': target.contentType });
        for (const message of target.toolCall(PIECES)) {
          response.write(message);
          await delay(EVERY_MS);
        }
        response.end();
      });
      const done = await read(llm);
      assert.equal(done?.finish, 'tool-calls');
      testMatch.like(done.toolCalls[0], { name: 'get_weather', input: { city: 'Paris' } });
    });

    test('[llm-t387] a stream that ends before its end is an error, never a finished answer', async () => {
      const llm = await opened((response) => {
        response.writeHead(200, { 'content-type': target.contentType });
        for (const message of target.toolCall(PIECES).slice(0, 4)) {
          response.write(message);
        }
        response.end();
      });
      assert.ok((await testTool.rejectionOf(read(llm))) instanceof LlmProviderError);
    });

    test('[llm-t388] an answer 429 is LlmQuotaError, for a chat and a stream', async () => {
      const llm = await opened((response) => {
        response.writeHead(429, { 'content-type': 'application/json', ...target.quotaHeaders });
        response.end(JSON.stringify({ message: 'slow down', error: { message: 'slow down' } }));
      });
      assert.ok((await testTool.rejectionOf(llm.chat(ASK))) instanceof LlmQuotaError);
      assert.ok((await testTool.rejectionOf(read(llm))) instanceof LlmQuotaError);
    });

    test('[llm-t389] a caller that goes while the provider works cancels the request itself, of a chat and a stream', async () => {
      const seen = { asked: 0, closed: 0 };
      const llm = await opened((response) => {
        seen.asked++;
        response.on('close', () => {
          seen.closed++;
        });
      });
      const calls = [
        (signal: AbortSignal) => llm.chat({ ...ASK, signal }),
        (signal: AbortSignal) => read(llm, signal),
      ];
      for (const [index, call] of calls.entries()) {
        const controller = new AbortController();
        const failure = testTool.rejectionOf(call(controller.signal));
        await vi.waitFor(() => {
          assert.equal(seen.asked, index + 1);
        });
        controller.abort();
        assert.ok((await failure) instanceof LlmCancelledError);
        await vi.waitFor(() => {
          assert.equal(seen.closed, index + 1);
        });
      }
    });
  });
}
