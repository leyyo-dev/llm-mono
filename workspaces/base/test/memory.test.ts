import { afterEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { testMatch } from '@leyyo/core/testing';
import { LlmRequestError, llms } from '@leyyo/llm';
import { LlmMemory } from '@leyyo/llm/testing';
import { llmSuite } from '@leyyo/llm/testing/suite';

describe('the shared suite on the memory model', () => {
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

describe('memory model', () => {
  afterEach(() => {
    llms.$testReset();
  });

  /** An open memory model. */
  const opened = async (): Promise<LlmMemory> => {
    const llm = LlmMemory.create('mem').configure({ model: 'memory' }).attach();
    await llm.connect();
    return llm;
  };

  test('[llm-t93] gives the pushed replies first, and keeps every prompt', async () => {
    const llm = await opened();
    llm.native.replies.push('first', {
      text: 'calling',
      toolCalls: [{ name: 'find', input: { q: 'x' }, id: 'c9' }, { name: 'list' }],
    });
    const hello = { messages: [{ role: 'user', content: 'Hello' }] } as const;
    assert.equal((await llm.chat(hello)).text, 'first');
    const second = await llm.chat(hello);
    assert.equal(second.finish, 'tool-calls');
    testMatch.same(second.toolCalls, [
      { id: 'c9', name: 'find', input: { q: 'x' } },
      { id: 'call_1', name: 'list', input: {} },
    ]);
    assert.equal((await llm.chat(hello)).text, 'Hello');
    assert.equal(llm.native.prompts.length, 3);
  });

  test('[llm-t94] stops at a stop text; a forced tool is called with a sample input', async () => {
    const llm = await opened();
    const stopped = await llm.chat({
      messages: [{ role: 'user', content: 'one two. three' }],
      stop: ['.'],
    });
    assert.equal(stopped.text, 'one two');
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
    testMatch.same(forced.toolCalls[0]?.input, {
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
    assert.equal(required.toolCalls[0]?.name, 'a');
  });

  test('[llm-t95] refuses a model it does not answer as', async () => {
    const llm = LlmMemory.create('strict')
      .configure({ model: 'm', models: ['m'] })
      .attach();
    await llm.connect();
    await assert.rejects(llm.embed({ model: 'other', inputs: ['a'] }), LlmRequestError);
    const vectors = (await llm.embed({ model: 'm', inputs: ['a b', '!!!'], dimensions: 4 }))
      .vectors;
    testMatch.same(
      vectors.map((v) => v.length),
      [4, 4],
    );
    testMatch.same(vectors[1], [1, 0, 0, 0]);
    await llm.close();
    await llm.close();
  });

  test('[llm-t96] takes images and files by URL, reasons and caches on request', async () => {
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
    assert.equal(response.reasoning, 'Thinking: Read this');
    assert.equal(response.text, 'Read this');
    testMatch.same(response.usage, { inputTokens: 2, outputTokens: 5, reasoningTokens: 3 });
    llm.native.replies.push({ reasoning: 'Hmm', text: 'Yes' });
    const chunks: unknown[] = [];
    for await (const chunk of llm.stream({
      messages: [{ role: 'user', content: 'Sure?' }],
      reasoning: { effort: 'low' },
    })) {
      chunks.push(chunk);
    }
    testMatch.same(chunks.slice(0, 2), [
      { type: 'reasoning', text: 'Hmm' },
      { type: 'text', text: 'Yes' },
    ]);
    assert.equal(
      (await llm.chat({ messages: [{ role: 'user', content: 'Plain' }] })).reasoning,
      undefined,
    );
  });

  test('[llm-t97] takes recordings of every audio type, inline and by URL', async () => {
    const llm = await opened();
    testMatch.same(llm.audioTypes, ['audio/*']);
    assert.equal(llm.hasAudioUrls, true);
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
    assert.equal(response.text, 'Transcribe');
    assert.equal(llm.native.prompts.at(-1)?.messages[0]?.content.length, 3);
  });
});
