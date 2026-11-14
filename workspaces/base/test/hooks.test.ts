import { afterEach, describe, expect, it } from 'vitest';
import { sourceHooks, type SourceOpened } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { LlmMemory, llms } from '@leyyo/llm';

// The hooks of the area and of one connection are in the contract suite (contract.test.ts, [9.7]
// and [9.8]); this is what the memory model reports.

afterEach(() => {
  llms.$testReset();
  sourceHooks.$testReset();
});

describe('[8.1] hooks of the LLM connections', () => {
  it('[8.1.1] a hook object gets opened and closed with the fields of the connection', async () => {
    const opened: SourceOpened[] = [];
    llms.hook({ opened: (e) => void opened.push(e) });
    const db = LlmMemory.create('social').configure({ model: 'memory' }).attach();
    await db.connect();
    await testTool.flush();
    expect(opened[0]).toMatchObject({
      area: 'llm',
      tech: 'memory',
      name: 'social',
      given: 'options',
      fields: { model: 'memory' },
      omitted: [],
      hasNative: false,
    });
    expect(opened[0]?.driver).toMatch(/LlmMemory$/);
    await db.close();
  });
});
