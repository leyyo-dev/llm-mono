import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { Config, ConfigLoadError, config, connections, testResets } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import {
  LlmConfig,
  LlmHost,
  llms,
  type LlmChatRequest,
  type LlmChunk,
  type LlmHook,
  type LlmSettings,
} from '@leyyo/llm';
import type { HookSet } from '@leyyo/core';
import { LlmMemory } from '@leyyo/llm/testing';
import { FakeLlm, FakeSetup, type FakeLibraryOptions, type FakeOptions } from './fake.ts';

const HELLO: LlmChatRequest = { messages: [{ role: 'user', content: 'Hello' }] };

afterEach(async () => {
  await reset();
});

/** Back to a process without connections or config. */
async function reset(): Promise<void> {
  vi.useRealTimers();
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  await testResets.$testRun();
}

/** Every chunk of a stream. */
async function chunksOf(stream: AsyncIterable<LlmChunk>): Promise<LlmChunk[]> {
  const chunks: LlmChunk[] = [];
  for await (const chunk of stream) {
    chunks.push(chunk);
  }
  return chunks;
}

@Config('llm.test.LazyFakeConfig', { prefix: 'LLM_LAZY', onDemand: true })
class LazyFakeConfig extends LlmConfig implements FakeOptions {}

/** The fake driver with a config class, `LLM_LAZY_*`, like a driver of a provider. */
class LazyFake extends FakeLlm {
  static createLazy(name?: string): FakeSetup {
    return new FakeSetup(
      name,
      (settings, n, library, hooks) => new LazyFake(n, settings, library, hooks),
      LazyFakeConfig,
      'LazyFake',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<FakeOptions, FakeOptions>,
    library: FakeLibraryOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super(name, settings, library, hooks);
  }
}

describe('LLM connections opened on their first call', () => {
  test('[llm-t277] first calls of every kind (chat, stream, embed, ping) share the one open', async () => {
    config.load({ sources: [testTool.source()] });
    const llm = FakeLlm.create('main')
      .configure({ model: 'fake-1', embeddingModel: 'emb-1' })
      .attach();
    const host = new LlmHost();
    await host.connect();
    try {
      assert.equal(llm.opens, 0);
      let release = (): void => undefined;
      llm.openHold = new Promise<void>((resolve) => {
        release = resolve;
      });
      const calls = [
        llm.chat(HELLO),
        chunksOf(llm.stream(HELLO)),
        llm.embed({ inputs: ['a', 'b'] }),
        llm.ping(),
      ];
      release();
      await Promise.all(calls);
      // One open for the four first calls.
      assert.equal(llm.opens, 1);
      assert.equal(llm.isConnected, true);
      assert.deepEqual(llm.native.calls.filter((c) => c !== 'check').sort(), [
        'complete',
        'embed emb-1',
        'stream',
      ]);
    } finally {
      await host.close();
    }
  });

  test('[llm-t278] the config is still checked at start; eager opens at start, LLM_EAGER wins', async () => {
    // A wrong config stops the start of a connection that would open later.
    config.load({ sources: [testTool.source({ LLM_LAZY_MAX_TOKENS: 'many' })] });
    const wrong = LazyFake.createLazy().configure(LazyFakeConfig).attach();
    await assert.rejects(new LlmHost().connect(), ConfigLoadError);
    assert.equal(wrong.isConnected, false);
    await reset();

    // The driver's own key, LLM_LAZY_EAGER, opens it at start.
    config.load({ sources: [testTool.source({ LLM_LAZY_EAGER: 'true' })] });
    const driverEager = LazyFake.createLazy().configure(LazyFakeConfig).attach();
    assert.equal(driverEager.$leyyo.isEager(), true);
    let host = new LlmHost();
    await host.connect();
    assert.equal(driverEager.isConnected, true);
    await host.close();
    await reset();

    // LLM_EAGER wins over the eager of each connection, either way.
    config.load({ sources: [testTool.source({ LLM_EAGER: 'false' })] });
    const held = FakeLlm.create('held').configure({ model: 'fake-1', eager: true }).attach();
    host = new LlmHost();
    await host.connect();
    assert.equal(held.isConnected, false);
    assert.equal(connections.find('llm', 'held')?.isIdle, true);
    await host.close();
    await reset();
    config.load({ sources: [testTool.source({ LLM_EAGER: 'true' })] });
    const forced = FakeLlm.create('forced').configure({ model: 'fake-1', eager: false }).attach();
    host = new LlmHost();
    await host.connect();
    assert.equal(forced.isConnected, true);
    await host.close();
  });

  test('[llm-t286] a memory connection opens at start, so its native reads at once; eager: false or LLM_EAGER=false leave it for its first use', async () => {
    config.load({ sources: [testTool.source()] });
    const memory = LlmMemory.create('memory').configure({ model: 'memory' }).attach();
    const lazy = LlmMemory.create('lazy').configure({ model: 'memory', eager: false }).attach();
    assert.equal(memory.$leyyo.isEager(), true);
    assert.equal(lazy.$leyyo.isEager(), false);
    const host = new LlmHost();
    await host.connect();
    try {
      assert.equal(memory.isConnected, true);
      assert.equal(connections.find('llm', 'memory')?.isIdle, false);
      // A test sets the replies before its first call, without a connect of its own.
      memory.native.replies.push('Hi');
      assert.equal((await memory.chat(HELLO)).text, 'Hi');
      assert.equal(memory.native.prompts.length, 1);
      assert.equal(lazy.isConnected, false);
      assert.equal(
        testTool.codeOf(() => lazy.native),
        'leyyo.llm.not-open',
      );
    } finally {
      await host.close();
    }
    await reset();

    // The area's key still wins over the default of the memory driver.
    config.load({ sources: [testTool.source({ LLM_EAGER: 'false' })] });
    const held = LlmMemory.create('held').configure({ model: 'memory' }).attach();
    assert.equal(held.$leyyo.isEager(), false);
  });
});

describe('an open that takes too long', () => {
  test('[llm-t385] it fails at its deadline, so the next call opens again; the client that opens late is closed', async () => {
    config.load({ sources: [testTool.source({ CONNECTIONS_OPEN_TIMEOUT_MS: '30' })] });
    const connection = FakeLlm.create().configure({ model: 'fake-1' }).attach();
    const host = new LlmHost();
    await host.connect();
    const gate = Promise.withResolvers<undefined>();
    connection.openHold = gate.promise;
    await testTool.rejectionOf(connection.chat(HELLO));
    await testTool.settle(5);
    connection.openHold = undefined;
    await connection.chat(HELLO);
    const live = connection.native;
    gate.resolve(undefined);
    await testTool.settle(5);
    assert.equal(connection.native, live);
    testMatch.same(
      connection.openedClients.map((c) => c.isClosed),
      [false, true],
    );
    // A signal aborted before opens nothing.
    await connection.close();
    await assert.rejects(connection.connect(AbortSignal.abort()));
    assert.equal(connection.isConnected, false);
    await host.close();
  });
});
