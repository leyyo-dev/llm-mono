import { afterEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { sourceHooks, type SourceOpened } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { llms } from '@leyyo/llm';
import { LlmMemory } from '@leyyo/llm/testing';

// The hooks of the area and of one connection are in the contract suite (contract.test.ts, [9.7]
// and [9.8]); this is what the memory model reports.

afterEach(() => {
  llms.$testReset();
  sourceHooks.$testReset();
});

describe('[8.1] hooks of the LLM connections', () => {
  test('[8.1.1] a hook object gets opened and closed with the fields of the connection', async () => {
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
});
