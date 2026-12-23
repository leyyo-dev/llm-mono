import { afterEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import {
  type BaseError,
  config,
  connections,
  Injectable,
  OnBootstrap,
  testResets,
} from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { LlmHost, llms, LlmUnavailableError } from '@leyyo/llm';
import { FakeLlm, fakeLibraryError } from './fake.ts';

afterEach(async () => {
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  await testResets.$testRun();
});

/** What the application's bootstrap hook of a test does; set by the test before the start. */
const steps: { bootstrap: () => Promise<void> | void } = {
  bootstrap: () => undefined,
};

/** An application class whose bootstrap hook runs after `LlmHost` opened the connections. */
@Injectable()
class AppSetup {
  @OnBootstrap({ after: [LlmHost] })
  async attach(): Promise<void> {
    await steps.bootstrap();
  }
}

function load(env: Record<string, string> = {}): void {
  config.load({ sources: [testTool.source(env, 'env')] });
}

describe('llm connections attached after the host took its list (record-39)', () => {
  test('[llm-t377] a connection attached in a bootstrap hook after the host has its health check and opens on its first call', async () => {
    const infra = testTool.infra();
    load();
    let late: FakeLlm | undefined;
    steps.bootstrap = () => {
      late = FakeLlm.create('late').configure({ model: 'fake-1', eager: false }).attach();
    };
    const lifecycle = testTool.lifecycle([LlmHost, AppSetup]);
    await lifecycle.start();
    try {
      assert.ok(late !== undefined);
      assert.equal(late.isConnected, false);
      assert.equal(connections.find('llm', 'late')?.isIdle, true);
      assert.ok(infra.checks.has('llm-late'));
      await late.ping();
      assert.equal(late.isConnected, true);
      assert.equal(late.opens, 1);
    } finally {
      await lifecycle.stop();
    }
  });

  test('[llm-t378] an eager connection attached in a bootstrap hook that cannot open fails the start with LlmUnavailableError', async () => {
    load({ CONNECTIONS_START_TRIES: '1' });
    steps.bootstrap = () => {
      const late = FakeLlm.create('late').configure({ model: 'fake-1', eager: true }).attach();
      late.failOpen = fakeLibraryError('unavailable', 'refused');
    };
    const lifecycle = testTool.lifecycle([LlmHost, AppSetup]);
    const error = (await testTool.rejectionOf(lifecycle.start())) as BaseError;
    testMatch.like(error.params, { target: 'LlmHost', member: 'connectLate' });
    assert.ok(error.$causes[0] instanceof LlmUnavailableError, String(error.$causes[0]));
    assert.equal(lifecycle.state, 'failed');
  });

  test('[llm-t379] a connection attached while the application runs opens on its first call and closes at shutdown', async () => {
    load();
    steps.bootstrap = () => undefined;
    const lifecycle = testTool.lifecycle([LlmHost, AppSetup]);
    await lifecycle.start();
    const late = FakeLlm.create('runtime').configure({ model: 'fake-1', eager: false }).attach();
    try {
      await late.ping();
      assert.equal(late.isConnected, true);
      assert.equal(late.opens, 1);
    } finally {
      await lifecycle.stop();
    }
    assert.equal(late.isConnected, false);
    // The watch ended with the host: one attached after the shutdown is not opened.
    const after = FakeLlm.create('after').configure({ model: 'fake-1', eager: true }).attach();
    await testTool.flush();
    assert.equal(after.opens, 0);
  });
});
