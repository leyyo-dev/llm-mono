import { afterEach, describe, expect, it } from 'vitest';
import { LlmRequestError, MemoryLlmModel, llms } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';

describe('[6] the shared suite on the memory model', () => {
  llmSuite(6, {
    attach: (name) =>
      MemoryLlmModel.create(name)
        .llm({ model: 'memory', embeddingModel: 'memory-embed' })
        .memory({ models: ['memory', 'memory-embed'] })
        .attach(),
  });
});

describe('[6.3] memory model', () => {
  afterEach(() => {
    llms.$testReset();
  });

  /** An open memory model. */
  const opened = async (): Promise<MemoryLlmModel> => {
    const llm = MemoryLlmModel.create('mem').llm({ model: 'memory' }).memory().attach();
    await llm.connect();
    return llm;
  };

  it('[6.3.1] gives the pushed replies first, and keeps every prompt', async () => {
    const llm = await opened();
    llm.native.replies.push('first', {
      text: 'calling',
      toolCalls: [{ name: 'find', input: { q: 'x' }, id: 'c9' }, { name: 'list' }],
    });
    const hello = { messages: [{ role: 'user', content: 'Hello' }] } as const;
    expect((await llm.chat(hello)).text).toBe('first');
    const second = await llm.chat(hello);
    expect(second.finish).toBe('tool-calls');
    expect(second.toolCalls).toEqual([
      { id: 'c9', name: 'find', input: { q: 'x' } },
      { id: 'call_1', name: 'list', input: {} },
    ]);
    expect((await llm.chat(hello)).text).toBe('Hello');
    expect(llm.native.prompts).toHaveLength(3);
  });

  it('[6.3.2] stops at a stop text; a forced tool is called with a sample input', async () => {
    const llm = await opened();
    const stopped = await llm.chat({
      messages: [{ role: 'user', content: 'one two. three' }],
      stop: ['.'],
    });
    expect(stopped.text).toBe('one two');
    const forced = await llm.chat({
      messages: [{ role: 'user', content: 'Hi' }],
      tools: [
        { name: 'a', description: 'A' },
        {
          name: 'b',
          description: 'B',
          parameters: {
            type: 'object',
            properties: {
              kind: { enum: ['x', 'y'] },
              fixed: { const: 7 },
              tags: { type: 'array', minItems: 1, items: { type: 'string' } },
              ok: { type: 'boolean' },
              none: { type: 'null' },
              size: { type: ['integer', 'null'], minimum: 3 },
              either: { anyOf: [{ type: 'number' }, { type: 'string' }] },
            },
          },
        },
      ],
      toolChoice: { name: 'b' },
    });
    expect(forced.toolCalls[0]?.input).toEqual({
      kind: 'x',
      fixed: 7,
      tags: ['text'],
      ok: false,
      none: null,
      size: 3,
      either: 0,
    });
    const required = await llm.chat({
      messages: [{ role: 'user', content: 'Hi' }],
      tools: [{ name: 'a', description: 'A' }],
      toolChoice: 'required',
    });
    expect(required.toolCalls[0]?.name).toBe('a');
  });

  it('[6.3.3] refuses a model it does not answer as', async () => {
    const llm = MemoryLlmModel.create('strict')
      .llm({ model: 'm' })
      .memory({ models: ['m'] })
      .attach();
    await llm.connect();
    await expect(llm.embed({ model: 'other', inputs: ['a'] })).rejects.toThrow(LlmRequestError);
    const vectors = (await llm.embed({ model: 'm', inputs: ['a b', '!!!'], dimensions: 4 }))
      .vectors;
    expect(vectors.map((v) => v.length)).toEqual([4, 4]);
    expect(vectors[1]).toEqual([1, 0, 0, 0]);
    await llm.close();
    await llm.close();
  });
});
