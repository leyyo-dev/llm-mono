import { afterEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { Config, config, connections, Field, testResets, type HookSet } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import {
  LlmConnectionScopeItems,
  LlmHost,
  LlmSetup,
  llms,
  type LlmConnectionScope,
  type LlmHook,
  type LlmOptions,
  type LlmSettings,
} from '@leyyo/llm';
import { LlmMemory, type LlmMemoryOptions } from '@leyyo/llm/testing';
import en from '../src/assets/i18n/en.json' with { type: 'json' };

afterEach(async () => {
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  await testResets.$testRun();
});

@Config('llm.test.ScopedMemoryConfig', { prefix: 'LLM_SCOPED_MEMORY', onDemand: true })
class ScopedMemoryConfig implements LlmOptions {
  @Field('leyyo.core.Integer')
  timeoutMs!: number;
}

/**
 * A memory LLM with a config whose options ask for a client per request, as a driver that turns
 * its config's values (`toOptions`) might.
 */
class ScopedMemory extends LlmMemory {
  static scoped(name?: string): LlmSetup<ScopedMemory, LlmMemoryOptions, ScopedMemoryConfig> {
    return new LlmSetup<ScopedMemory, LlmMemoryOptions, ScopedMemoryConfig>(
      name,
      (settings, n, _library, hooks) => new ScopedMemory(n, settings, hooks),
      ScopedMemoryConfig,
      'ScopedMemory',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmMemoryOptions, ScopedMemoryConfig>,
    hooks: HookSet<LlmHook> | undefined,
  ) {
    super(name, settings, hooks);
  }

  protected override toOptions(values: LlmMemoryOptions): LlmMemoryOptions {
    return { timeoutMs: values.timeoutMs, connectionScope: 'request' };
  }
}

/** A memory LLM that opens a client per request, as an edge driver would. */
class EdgeMemory extends LlmMemory {
  static edge(name?: string): LlmSetup<EdgeMemory, LlmMemoryOptions> {
    return new LlmSetup<EdgeMemory, LlmMemoryOptions>(
      name,
      (settings, n, _library, hooks) => new EdgeMemory(n, settings, hooks),
      undefined,
      'EdgeMemory',
    );
  }

  protected override get connectionScopes(): readonly LlmConnectionScope[] {
    return ['process', 'request'];
  }
}

describe('connection scope', () => {
  test('[llm-t288] a connection runs for the process; a driver without request refuses it at attach, or at start from a config; the lazy open stays', async () => {
    config.load({ sources: [testTool.source()] });
    const main = LlmMemory.create('main').configure({}).attach();
    const given = LlmMemory.create('given')
      .configure({ connectionScope: 'process', eager: false })
      .attach();
    assert.equal(main.connectionScope, 'process');
    assert.equal(given.connectionScope, 'process');
    // The scope does not change when a connection opens (dsr.3.8): read at start, opened on use.
    const host = new LlmHost();
    await host.connect();
    assert.equal(main.isConnected, true);
    assert.equal(given.isConnected, false);
    await given.ping();
    assert.equal(given.isConnected, true);
    await host.close();
    assert.equal(
      testTool.codeOf(() =>
        LlmMemory.create('edge').configure({ connectionScope: 'request' }).attach(),
      ),
      'leyyo.llm.unsupported-scope',
    );

    connections.$testReset();
    llms.$testReset();
    config.$testReset();
    ScopedMemory.scoped().configure(ScopedMemoryConfig).attach();
    config.load({ sources: [testTool.source({ LLM_SCOPED_MEMORY_TIMEOUT_MS: '1000' })] });
    assert.equal(
      await testTool.rejectionCodeOf(new LlmHost().connect()),
      'leyyo.llm.unsupported-scope',
    );
  });

  test('[llm-t289] a driver that runs per request takes the request scope; every scope has a text', async () => {
    config.load({ sources: [testTool.source()] });
    const edge = EdgeMemory.edge('edge').configure({ connectionScope: 'request' }).attach();
    assert.equal(edge.connectionScope, 'request');
    const host = new LlmHost();
    await host.connect();
    // The memory driver is eager by default; under the request scope that default is ignored.
    assert.equal(edge.isConnected, false);
    await edge.ping();
    assert.equal(edge.isConnected, true);
    await host.close();

    // Never eager with the request scope: `eager: true` is refused at attach, `LLM_EAGER` at start.
    assert.equal(
      testTool.codeOf(() =>
        EdgeMemory.edge('eager').configure({ connectionScope: 'request', eager: true }).attach(),
      ),
      'leyyo.llm.eager-request',
    );
    connections.$testReset();
    llms.$testReset();
    config.$testReset();
    EdgeMemory.edge('edge').configure({ connectionScope: 'request' }).attach();
    config.load({ sources: [testTool.source({ LLM_EAGER: 'true' }, 'env')] });
    assert.equal(
      await testTool.rejectionCodeOf(new LlmHost().connect()),
      'leyyo.llm.eager-request',
    );

    const texts = (en as Record<string, Record<string, string> | undefined>)[
      'leyyo.llm.LlmConnectionScope'
    ];
    testMatch.same(Object.keys(texts ?? {}).sort(), [...LlmConnectionScopeItems].sort());
  });
});
