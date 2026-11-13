import { afterEach, describe, expect, it } from 'vitest';
import { LlmRequestError, LlmMemory, llms } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';

describe('[6] the shared suite on the memory model', () => {
  llmSuite(6, {
    attach: (name) =>
      LlmMemory.create(name)
        .configure({
          model: 'memory',
          embeddingModel: 'memory-embed',
          models: ['memory', 'memory-embed'],
        })
        .attach(),
  });
});

describe('[6.3] memory model', () => {
  afterEach(() => {
    llms.$testReset();
  });

  /** An open memory model. */
  const opened = async (): Promise<LlmMemory> => {
    const llm = LlmMemory.create('mem').configure({ model: 'memory' }).attach();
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
    const llm = LlmMemory.create('strict')
      .configure({ model: 'm', models: ['m'] })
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

  it('[6.3.4] takes images and files by URL, reasons and caches on request', async () => {
    const llm = await opened();
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Read this' },
            { type: 'image', url: 'https://example.com/a.png' },
            { type: 'file', mediaType: 'application/pdf', url: 'https://example.com/a.pdf' },
            { type: 'file', mediaType: 'text/csv', data: 'YQ==' },
          ],
        },
      ],
      reasoning: { budgetTokens: 2048 },
      promptCache: true,
    });
    expect(response.reasoning).toBe('Thinking: Read this');
    expect(response.text).toBe('Read this');
    expect(response.usage).toEqual({ inputTokens: 2, outputTokens: 5, reasoningTokens: 3 });
    llm.native.replies.push({ reasoning: 'Hmm', text: 'Yes' });
    const chunks: unknown[] = [];
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Sure?' }],
      reasoning: { effort: 'low' },
    })) {
      chunks.push(chunk);
    }
    expect(chunks.slice(0, 2)).toEqual([
      { type: 'reasoning', text: 'Hmm' },
      { type: 'text', text: 'Yes' },
    ]);
    expect((await llm.chat({ messages: [{ role: 'user', content: 'Plain' }] })).reasoning).toBe(
      undefined,
    );
  });

  it('[6.3.5] takes recordings of every audio type, inline and by URL', async () => {
    const llm = await opened();
    expect(llm.audioTypes).toEqual(['audio/*']);
    expect(llm.hasAudioUrls).toBe(true);
    const response = await llm.chat({
      messages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Transcribe' },
            { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' },
            { type: 'audio', mediaType: 'audio/mpeg', url: 'https://example.com/a.mp3' },
          ],
        },
      ],
    });
    expect(response.text).toBe('Transcribe');
    expect(llm.native.prompts.at(-1)?.messages[0]?.content).toHaveLength(3);
  });
});
