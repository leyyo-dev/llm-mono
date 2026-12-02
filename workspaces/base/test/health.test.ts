import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, connections, ServiceUnavailableError, testResets } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import {
  LlmAuthenticationError,
  LlmHost,
  LlmTimeoutError,
  LlmUnavailableError,
  llms,
  type LlmChatRequest,
} from '@leyyo/llm';
import { fakeLibraryError, FakeLlm } from './fake.ts';

const HELLO: LlmChatRequest = { messages: [{ role: 'user', content: 'Hello' }] };

afterEach(async () => {
  vi.useRealTimers();
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  // Unplugs the recorder of the core contracts (healthChecks, metricFactory, drainNeeds).
  await testResets.$testRun();
});

describe('health checks', () => {
  test('[llm-t88] every connection gets a non-critical check in healthChecks of the core', async () => {
    config.load({ sources: [testTool.source()] });
    const infra = testTool.infra();
    // Eager: the check runs on an open connection (an idle one is llm-t277).
    const main = FakeLlm.create('main').configure({ eager: true }).attach();
    const host = new LlmHost();
    await host.connect();
    const check = infra.checks.get('llm-main');
    assert.ok(check !== undefined);
    assert.equal(check.critical, false);
    await check.check(new AbortController().signal);
    assert.ok(main.native.calls.includes('check'));
    await host.close();
  });

  test('[llm-t89] ping fails on a closed model', async () => {
    const llm = FakeLlm.create('closed').configure({}).attach();
    await assert.rejects(llm.ping(), LlmUnavailableError);
  });
  test('[llm-t90] an optional provider found unavailable by a call fails fast until a ping answers', async () => {
    vi.useFakeTimers();
    config.load({ sources: [testTool.source()] });
    const remote = FakeLlm.create('remote')
      .configure({ model: 'fake-1', eager: true })
      .optional()
      .attach();
    const host = new LlmHost();
    await host.connect();
    remote.native.next = fakeLibraryError('unavailable', 'refused');
    await assert.rejects(remote.chat(HELLO), LlmUnavailableError);
    assert.equal(connections.find('llm', 'remote')?.isUp, false);
    const calls = remote.native.calls.length;
    await assert.rejects(remote.chat(HELLO), LlmUnavailableError);
    assert.equal(remote.native.calls.length, calls);
    await vi.advanceTimersByTimeAsync(1000);
    assert.ok(remote.native.calls.includes('check'));
    assert.equal(connections.find('llm', 'remote')?.isUp, true);
    await remote.chat(HELLO);
    await host.close();
  });

  test('[llm-t91] a timeout or refused credentials leave an optional connection up', async () => {
    config.load({ sources: [testTool.source()] });
    const remote = FakeLlm.create('slow')
      .configure({ model: 'fake-1', timeoutMs: 20, eager: true })
      .optional()
      .attach();
    const host = new LlmHost();
    await host.connect();
    remote.native.hold = () => new Promise(() => undefined);
    await assert.rejects(remote.chat(HELLO), LlmTimeoutError);
    assert.equal(connections.find('llm', 'slow')?.isUp, true);
    remote.native.hold = undefined;
    remote.native.next = fakeLibraryError('auth', 'bad key');
    const error = await testTool.rejectionOf(remote.chat(HELLO));
    assert.ok(error instanceof LlmAuthenticationError);
    assert.ok(!(error instanceof ServiceUnavailableError));
    assert.equal(connections.find('llm', 'slow')?.isUp, true);
    assert.equal((await remote.chat(HELLO)).text, 'ok');
    await host.close();
  });

  test('[llm-t292] an answer that stalled past the limits of undici is a timeout, never an unreachable provider', async () => {
    config.load({ sources: [testTool.source()] });
    const remote = FakeLlm.create('stalled')
      .configure({ model: 'fake-1', eager: true })
      .optional()
      .attach();
    const host = new LlmHost();
    await host.connect();
    for (const code of ['UND_ERR_HEADERS_TIMEOUT', 'UND_ERR_BODY_TIMEOUT']) {
      // `fetch failed` of Node, its undici code in the cause, wrapped as the driver's library does.
      const stalled = Object.assign(fakeLibraryError('unavailable', 'connection error'), {
        cause: Object.assign(new TypeError('fetch failed'), {
          cause: Object.assign(new Error('x'), { code }),
        }),
      });
      remote.native.next = stalled;
      const e = await testTool.rejectionOf(remote.chat(HELLO));
      assert.ok(e instanceof LlmTimeoutError, `${code}: ${String(e)}`);
      assert.equal(e.params['reason'], code);
      // One slow call says nothing of the provider: the optional connection stays up.
      assert.equal(connections.find('llm', 'stalled')?.isUp, true);
    }
    await remote.chat(HELLO);
    await host.close();
  });
});
