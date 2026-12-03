import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { Logger, ServiceUnavailableError, sourceHooks, type SourceOpened } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { llms } from '@leyyo/llm';
import { LlmMemory } from '@leyyo/llm/testing';

// The hooks of the area and of one connection are in the contract suite (contract.test.ts); this
// is what the memory model reports.

afterEach(() => {
  vi.restoreAllMocks();
  llms.$testReset();
  sourceHooks.$testReset();
});

describe('hooks of the LLM connections', () => {
  test('[llm-t92] a hook object gets opened and closed with the fields of the connection', async () => {
    const opened: SourceOpened[] = [];
    llms.hook({ opened: (e) => void opened.push(e) });
    const db = LlmMemory.create('social').configure({ model: 'memory' }).attach();
    await db.connect();
    await testTool.flush();
    testMatch.like(opened[0], {
      area: 'llm',
      tech: 'memory',
      name: 'social',
      given: 'options',
      fields: { model: 'memory' },
      omitted: [],
      hasNative: false,
    });
    assert.match(opened[0]?.driver ?? '', /LlmMemory$/);
    await db.close();
  });

  test('[llm-t305] hooks are never awaited by connect or close; a failing one is logged and dropped', async () => {
    const warn = vi.fn();
    vi.spyOn(Logger.prototype as unknown as Record<'warn', unknown>, 'warn', 'get').mockReturnValue(
      warn,
    );
    // A hook that never settles: connect and close still end.
    llms.hook({ opened: () => new Promise<void>(() => undefined), closed: () => undefined });
    const failure = new ServiceUnavailableError();
    llms.hook({
      opened: () => {
        throw failure;
      },
      closed: () => Promise.reject(failure),
    });
    const llm = LlmMemory.create('hooked').configure({ model: 'memory' }).attach();
    await llm.connect();
    assert.equal(llm.isConnected, true);
    await llm.close();
    await testTool.flush();
    assert.ok(warn.mock.calls.length >= 2);
    for (const call of warn.mock.calls) {
      assert.equal(call[0], 'a hook failed');
    }
  });
});
