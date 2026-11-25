import { afterEach, beforeEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import type {
  LanguageModelV4Message,
  LanguageModelV4StreamPart,
  LanguageModelV4ToolResultOutput,
} from '@ai-sdk/provider';
import { DeveloperError } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { setFlagsFromString } from 'node:v8';
import { runInNewContext } from 'node:vm';
import {
  LlmCancelledError,
  LlmRequestError,
  llms,
  type LlmChatResponse,
  type LlmDelta,
  type LlmPrompt,
} from '@leyyo/llm';
import { LlmMemory, LlmMemorySetup, type MemoryLlmData } from '@leyyo/llm/testing';
import { LeyyoEmbeddingModel, LeyyoLanguageModel, LeyyoProvider } from '@leyyo/llm-ai-sdk';
import {
  embed,
  embedMany,
  generateText,
  jsonSchema,
  Output,
  stepCountIs,
  streamText,
  tool,
} from 'ai';

/** The memory model of the tests, open. */
let llm: LlmMemory;

/** A memory model whose streams give one piece, then wait until their signal aborts. */
class StallingLlm extends LlmMemory {
  /** The signals of the streams, in order. */
  readonly signals: AbortSignal[] = [];

  static stalling(name: string): LlmMemorySetup {
    return new LlmMemorySetup(
      name,
      (settings, n, _library, hooks) => new StallingLlm(n, settings, hooks),
      undefined,
      'StallingLlm',
    );
  }

  protected override async *streamReply(
    _native: MemoryLlmData,
    prompt: LlmPrompt,
  ): AsyncIterable<LlmDelta> {
    this.signals.push(prompt.signal);
    yield { type: 'text', text: 'Hel' };
    await new Promise<void>((_resolve, reject) => {
      prompt.signal.addEventListener('abort', () => {
        reject(new Error('aborted'));
      });
    });
  }
}

/** The garbage collector of V8, for the test of a dropped stream. */
function gcOf(): () => void {
  setFlagsFromString('--expose-gc');
  return runInNewContext('gc') as () => void;
}

/** The parts of a stream. */
async function partsOf(
  stream: ReadableStream<LanguageModelV4StreamPart>,
): Promise<LanguageModelV4StreamPart[]> {
  const parts: LanguageModelV4StreamPart[] = [];
  for await (const part of stream) {
    parts.push(part);
  }
  return parts;
}

beforeEach(async () => {
  llm = LlmMemory.create('mem')
    .configure({
      model: 'memory',
      embeddingModel: 'memory-embed',
      models: ['memory', 'memory-embed'],
      dimensions: 8,
    })
    .attach();
  await llm.connect();
});

afterEach(async () => {
  await llm.close();
  llms.$testReset();
});

describe('language model', () => {
  test('[llm-t29] generates text with the system prompt, the finish reason and the usage', async () => {
    const result = await generateText({
      model: new LeyyoLanguageModel({ llm: 'mem' }),
      instructions: 'Be short.',
      prompt: 'hello there',
      maxOutputTokens: 5,
      temperature: 0.5,
      topP: 0.9,
    });
    assert.equal(result.text, 'hello there');
    assert.equal(result.finishReason, 'stop');
    assert.equal(result.usage.inputTokens, 4);
    assert.equal(result.usage.outputTokens, 2);
    assert.equal(result.finalStep.response.modelId, 'memory');
    const prompt = llm.native.prompts[0];
    assert.equal(prompt?.system, 'Be short.');
    assert.equal(prompt.maxTokens, 5);
    assert.equal(prompt.temperature, 0.5);
    assert.equal(prompt.topP, 0.9);
  });

  test('[llm-t30] streams the text as it comes, then the finish reason and the usage', async () => {
    const result = streamText({
      model: new LeyyoLanguageModel({ llm, model: 'memory' }),
      prompt: 'one two three',
      stopSequences: ['three'],
    });
    const pieces: string[] = [];
    for await (const piece of result.textStream) {
      pieces.push(piece);
    }
    testMatch.same(pieces, ['one ', 'two ']);
    assert.equal(await result.finishReason, 'stop');
    assert.equal((await result.usage).outputTokens, 2);
    testMatch.same(llm.native.prompts[0]?.stop, ['three']);
  });

  test('[llm-t31] runs the tools of the AI SDK and sends their results back', async () => {
    const result = await generateText({
      model: new LeyyoLanguageModel({ llm: 'mem' }),
      prompt: 'call lookup please',
      tools: {
        lookup: tool({
          description: 'Looks a word up',
          inputSchema: jsonSchema<{ word: string }>({
            type: 'object',
            properties: { word: { type: 'string' } },
          }),
          execute: ({ word }) => ({ found: word }),
        }),
      },
      stopWhen: stepCountIs(3),
    });
    assert.equal(result.steps.length, 2);
    assert.equal(result.steps[0]?.finishReason, 'tool-calls');
    testMatch.same(result.steps[0].toolCalls[0]?.input, { word: 'text' });
    assert.equal(result.text, '{"found":"text"}');
    const second = llm.native.prompts[1];
    assert.equal(second?.messages[1]?.role, 'assistant');
    testMatch.same(second.messages[2], {
      role: 'tool',
      content: [
        {
          type: 'tool-result',
          id: result.steps[0].toolCalls[0]?.toolCallId,
          name: 'lookup',
          output: '{"found":"text"}',
        },
      ],
    });
  });

  test('[llm-t32] forces a tool by its name and streams the call', async () => {
    const tools = {
      first: tool({
        description: 'First',
        inputSchema: jsonSchema<Record<string, never>>({ type: 'object' }),
        execute: () => 'first',
      }),
      second: tool({
        description: 'Second',
        inputSchema: jsonSchema<{ n: number }>({
          type: 'object',
          properties: { n: { type: 'number' } },
        }),
        execute: () => 'second',
      }),
    };
    const result = streamText({
      model: new LeyyoLanguageModel({ llm: 'mem' }),
      prompt: 'anything',
      tools,
      toolChoice: { type: 'tool', toolName: 'second' },
    });
    const calls = await result.toolCalls;
    testMatch.same(
      calls.map((c) => [c.toolName, c.input]),
      [['second', { n: 0 }]],
    );
    assert.equal(await result.finishReason, 'tool-calls');
    testMatch.same(llm.native.prompts[0]?.toolChoice, { name: 'second' });
  });

  test('[llm-t33] gives structured output through the JSON response format', async () => {
    const result = await generateText({
      model: new LeyyoLanguageModel({ llm: 'mem' }),
      prompt: 'a city',
      output: Output.object({
        schema: jsonSchema<{ name: string; size: number }>({
          type: 'object',
          properties: { name: { type: 'string' }, size: { type: 'number', minimum: 3 } },
          required: ['name', 'size'],
        }),
        name: 'city',
      }),
    });
    testMatch.same(result.output, { name: 'text', size: 3 });
    assert.equal(llm.native.prompts[0]?.output?.name, 'city');
  });

  test('[llm-t34] sends images inline and the messages of a chat', async () => {
    await generateText({
      model: new LeyyoLanguageModel({ llm: 'mem' }),
      messages: [
        { role: 'user', content: 'first' },
        { role: 'assistant', content: 'answer' },
        {
          role: 'user',
          content: [
            { type: 'text', text: 'look' },
            { type: 'file', data: new Uint8Array([1, 2, 3]), mediaType: 'image/png' },
          ],
        },
      ],
    });
    testMatch.same(llm.native.prompts[0]?.messages, [
      { role: 'user', content: [{ type: 'text', text: 'first' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'answer' }] },
      {
        role: 'user',
        content: [
          { type: 'text', text: 'look' },
          { type: 'image', mediaType: 'image/png', data: 'AQID' },
        ],
      },
    ]);
  });

  test('[llm-t35] lets the errors of the LLM through unchanged', async () => {
    const error = await testTool.rejectionOf(
      generateText({
        model: new LeyyoLanguageModel({ llm: 'mem', model: 'unknown' }),
        prompt: 'hi',
        maxRetries: 0,
      }),
    );
    assert.ok(error instanceof LlmRequestError);
    const controller = new AbortController();
    controller.abort();
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const cancelled = await testTool.rejectionOf(
      model.doGenerate({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        abortSignal: controller.signal,
      }),
    );
    assert.ok(cancelled instanceof LlmCancelledError);
  });

  test('[llm-t275] a refusal names its way out in the message and keeps the fix of its key', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const e = await model.doGenerate({ prompt: [user], topK: 3 }).catch((x: unknown) => x);
    assert.ok(e instanceof DeveloperError);
    assert.equal(e.code, 'leyyo.llm.ai-sdk.unsupported');
    assert.ok(
      e.message.startsWith(
        'A Leyyo LLM cannot take the setting topK of the AI SDK. Leave topK out',
      ),
    );
    assert.ok(String(e.params['fix']).startsWith('Leave the feature out of the generateText'));
  });

  test('[llm-t36] refuses what a Leyyo request has no place for', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const refused = async (call: Promise<unknown>): Promise<string> => {
      const e = await call.catch((x: unknown) => x);
      assert.ok(e instanceof DeveloperError);
      assert.equal(e.code, 'leyyo.llm.ai-sdk.unsupported');
      return String(e.params['feature']);
    };
    assert.equal(await refused(model.doGenerate({ prompt: [user], topK: 3 })), 'the setting topK');
    assert.equal(
      await refused(model.doGenerate({ prompt: [user], reasoning: 'max' })),
      'the reasoning effort max',
    );
    assert.equal(
      await refused(model.doGenerate({ prompt: [user], headers: { 'X-Trace': '1' } })),
      'headers',
    );
    assert.equal(
      await refused(
        model.doGenerate({ prompt: [user, { role: 'system', content: 'late' }, user] }),
      ),
      'a system message after the first message',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [
            {
              role: 'user',
              content: [
                {
                  type: 'file',
                  mediaType: 'application/pdf',
                  data: { type: 'reference', reference: { openai: 'file-1' } },
                },
              ],
            },
          ],
        }),
      ),
      'a file by a provider reference',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [user],
          tools: [{ type: 'provider', id: 'openai.web_search', name: 'search', args: {} }],
        }),
      ),
      'the provider tool openai.web_search',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [
            user,
            {
              role: 'assistant',
              content: [
                {
                  type: 'reasoning-file',
                  mediaType: 'image/png',
                  data: { type: 'data', data: 'AA' },
                },
              ],
            },
            user,
          ],
        }),
      ),
      'a reasoning-file part of an assistant message',
    );
  });

  test('[llm-t37] fails the stream call before the first piece, and later as an error part', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem', model: 'unknown' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const error = await testTool.rejectionOf(model.doStream({ prompt: [user] }));
    assert.ok(error instanceof LlmRequestError);
    const ok = new LeyyoLanguageModel({ llm: 'mem' });
    const { stream } = await ok.doStream({ prompt: [user] });
    const parts = await partsOf(stream);
    testMatch.same(
      parts.map((p) => p.type),
      ['stream-start', 'text-start', 'text-delta', 'text-end', 'response-metadata', 'finish'],
    );
    const controller = new AbortController();
    const cancelled = await ok.doStream({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'one two three four' }] }],
      abortSignal: controller.signal,
    });
    const reader = cancelled.stream.getReader();
    await reader.read();
    await reader.read();
    controller.abort();
    const rest: LanguageModelV4StreamPart[] = [];
    for (;;) {
      const next = await reader.read();
      if (next.done) {
        break;
      }
      rest.push(next.value);
    }
    const last = rest.at(-1);
    assert.equal(last?.type, 'error');
    assert.ok(last.error instanceof LlmCancelledError);
  });

  test('[llm-t38] takes the model of the LLM, and the LLM main when none is given', () => {
    assert.equal(new LeyyoLanguageModel({ llm: 'mem' }).modelId, 'memory');
    assert.equal(new LeyyoLanguageModel({ llm, model: 'other' }).modelId, 'other');
    assert.throws(() => new LeyyoLanguageModel().llm, DeveloperError);
  });

  test('[llm-t39] cancelling a stream aborts its request at once, also while a piece is pending', async () => {
    const stalling = StallingLlm.stalling('stalling').configure({ model: 'memory' }).attach();
    await stalling.connect();
    const model = new LeyyoLanguageModel({ llm: 'stalling' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const { stream } = await model.doStream({ prompt: [user] });
    const reader = stream.getReader();
    const types: string[] = [];
    for (let index = 0; index < 3; index++) {
      const next = await reader.read();
      types.push(next.value?.type ?? 'done');
    }
    testMatch.same(types, ['stream-start', 'text-start', 'text-delta']);
    // The next read waits for a piece the provider never sends.
    void reader.read().catch(() => undefined);
    const signals = (stalling as StallingLlm).signals;
    assert.equal(signals.at(-1)?.aborted, false);
    const cancelled = await Promise.race([
      reader.cancel().then(() => 'cancelled'),
      new Promise((resolve) => setTimeout(resolve, 1000, 'hung')),
    ]);
    assert.equal(cancelled, 'cancelled');
    assert.equal(signals.at(-1)?.aborted, true);
    await stalling.close();
  });

  test('[llm-t40] a stream dropped unread aborts its request once it is collected', async () => {
    const gc = gcOf();
    const stalling = StallingLlm.stalling('dropped').configure({ model: 'memory' }).attach();
    await stalling.connect();
    const model = new LeyyoLanguageModel({ llm: 'dropped' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    await (async () => {
      await model.doStream({ prompt: [user] });
    })();
    const signals = (stalling as StallingLlm).signals;
    assert.equal(signals.length, 1);
    await vi.waitFor(
      async () => {
        gc();
        await new Promise((resolve) => setTimeout(resolve, 10));
        assert.equal(signals[0]?.aborted, true);
      },
      { timeout: 3000, interval: 20 },
    );
    await stalling.close();
  });
});

describe('files and reasoning', () => {
  test('[llm-t41] sends files inline and by URL, and texts as files', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    await model
      .doGenerate({
        prompt: [
          {
            role: 'user',
            content: [
              { type: 'text', text: 'read' },
              {
                type: 'file',
                mediaType: 'application/pdf',
                filename: 'a.pdf',
                data: { type: 'data', data: new Uint8Array([1, 2, 3]) },
              },
              { type: 'file', mediaType: 'text/plain', data: { type: 'text', text: 'hi' } },
              {
                type: 'file',
                mediaType: 'image/png',
                data: { type: 'url', url: new URL('https://example.com/a.png') },
              },
            ],
          },
        ],
      })
      .catch(() => undefined);
    const sent = chat.mock.calls[0]?.[0].messages[0]?.content;
    testMatch.same(sent, [
      { type: 'text', text: 'read' },
      { type: 'file', mediaType: 'application/pdf', name: 'a.pdf', data: 'AQID' },
      { type: 'file', mediaType: 'text/plain', data: 'aGk=' },
      { type: 'image', mediaType: 'image/png', url: 'https://example.com/a.png' },
    ]);
  });

  test('[llm-t42] sends reasoning back with its signature', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    await model
      .doGenerate({
        prompt: [
          { role: 'user', content: [{ type: 'text', text: 'think' }] },
          {
            role: 'assistant',
            content: [
              {
                type: 'reasoning',
                text: 'hm',
                providerOptions: { leyyo: { signature: 'sig' } },
              },
              { type: 'text', text: 'done' },
            ],
          },
          { role: 'user', content: [{ type: 'text', text: 'again' }] },
        ],
      })
      .catch(() => undefined);
    const sent = chat.mock.calls[0]?.[0].messages[1]?.content;
    testMatch.same(typeof sent === 'string' ? undefined : sent?.[0], {
      type: 'reasoning',
      text: 'hm',
      signature: 'sig',
    });
  });
  test('[llm-t43] gives reasoning with its signature, the usage of the cache and the effort', async () => {
    const response: LlmChatResponse = {
      model: 'memory',
      message: {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'hm', signature: 'sig' },
          { type: 'text', text: 'yes' },
        ],
      },
      text: 'yes',
      toolCalls: [],
      finish: 'stop',
      usage: {
        inputTokens: 10,
        outputTokens: 6,
        cachedInputTokens: 4,
        cacheWriteTokens: 1,
        reasoningTokens: 2,
      },
    };
    const chat = vi.spyOn(llm, 'chat').mockResolvedValue(response);
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const result = await model.doGenerate({ prompt: [user], reasoning: 'high' });
    testMatch.same(chat.mock.calls[0]?.[0].reasoning, { effort: 'high' });
    testMatch.same(result.content, [
      { type: 'reasoning', text: 'hm', providerMetadata: { leyyo: { signature: 'sig' } } },
      { type: 'text', text: 'yes' },
    ]);
    testMatch.same(result.usage, {
      inputTokens: { total: 10, noCache: 5, cacheRead: 4, cacheWrite: 1 },
      outputTokens: { total: 6, text: 4, reasoning: 2 },
    });
    await model.doGenerate({ prompt: [user], reasoning: 'none' });
    assert.equal(chat.mock.calls[1]?.[0].reasoning, undefined);
  });

  test('[llm-t44] streams reasoning, then the text, and ends the reasoning with its signature', async () => {
    const response: LlmChatResponse = {
      model: 'memory',
      message: {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'hm', signature: 'sig' },
          { type: 'text', text: 'yes' },
        ],
      },
      text: 'yes',
      toolCalls: [],
      finish: 'stop',
      usage: { inputTokens: 1, outputTokens: 2 },
    };
    vi.spyOn(llm, 'stream').mockImplementation(async function* () {
      await Promise.resolve();
      yield { type: 'reasoning', text: 'hm' };
      yield { type: 'text', text: 'yes' };
      yield { type: 'done', response };
    });
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const { stream } = await model.doStream({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
    });
    const parts = await partsOf(stream);
    testMatch.same(parts.slice(1, 6), [
      { type: 'reasoning-start', id: 'reasoning-0' },
      { type: 'reasoning-delta', id: 'reasoning-0', delta: 'hm' },
      { type: 'text-start', id: 'text-0' },
      { type: 'text-delta', id: 'text-0', delta: 'yes' },
      { type: 'text-end', id: 'text-0' },
    ]);
    testMatch.same(parts[6], {
      type: 'reasoning-end',
      id: 'reasoning-0',
      providerMetadata: { leyyo: { signature: 'sig' } },
    });
  });
  test('[llm-t45] sends file parts of an audio type as recordings; a driver without them refuses', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const prompt: LanguageModelV4Message[] = [
      {
        role: 'user',
        content: [
          { type: 'text', text: 'hear' },
          {
            type: 'file',
            mediaType: 'audio/wav',
            data: { type: 'data', data: new Uint8Array([82, 73, 70, 70]) },
          },
          {
            type: 'file',
            mediaType: 'audio/mpeg',
            data: { type: 'url', url: new URL('https://example.com/a.mp3') },
          },
        ],
      },
    ];
    await model.doGenerate({ prompt });
    testMatch.same(chat.mock.calls[0]?.[0].messages[0]?.content, [
      { type: 'text', text: 'hear' },
      { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' },
      { type: 'audio', mediaType: 'audio/mpeg', url: 'https://example.com/a.mp3' },
    ]);
    const deaf = LlmMemory.create('deaf').configure({ model: 'memory' }).attach();
    await deaf.connect();
    vi.spyOn(deaf, 'audioTypes', 'get').mockReturnValue([]);
    const e = await new LeyyoLanguageModel({ llm: deaf })
      .doGenerate({ prompt })
      .catch((x: unknown) => x);
    assert.ok(e instanceof DeveloperError);
    assert.equal(e.code, 'leyyo.llm.not-supported');
    await deaf.close();
  });
});

describe('tool results and settings', () => {
  test('[llm-t46] sends every kind of tool result as text', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const result = (id: string, output: LanguageModelV4ToolResultOutput) => ({
      type: 'tool-result' as const,
      toolCallId: id,
      toolName: 'f',
      output,
    });
    await model
      .doGenerate({
        prompt: [
          { role: 'system', content: 'a' },
          { role: 'system', content: 'b' },
          { role: 'user', content: [{ type: 'text', text: 'hi' }] },
          {
            role: 'assistant',
            content: [
              { type: 'tool-call', toolCallId: '1', toolName: 'f', input: '{"a":1}' },
              { type: 'tool-call', toolCallId: '2', toolName: 'f', input: '' },
            ],
          },
          {
            role: 'tool',
            content: [
              result('1', { type: 'json', value: { a: 1 } }),
              result('2', { type: 'error-text', value: 'bad' }),
              result('3', { type: 'error-json', value: { e: 1 } }),
              result('4', { type: 'execution-denied' }),
              result('5', { type: 'content', value: [{ type: 'text', text: 'x' }] }),
            ],
          },
        ],
        responseFormat: { type: 'json' },
      })
      .catch(() => undefined);
    const request = chat.mock.calls[0]?.[0];
    assert.equal(request?.system, 'a\n\nb');
    testMatch.same(request.output, { schema: { type: 'object' } });
    testMatch.same(request.messages[1]?.content, [
      { type: 'tool-call', id: '1', name: 'f', input: { a: 1 } },
      { type: 'tool-call', id: '2', name: 'f', input: {} },
    ]);
    testMatch.same(request.messages[2]?.content, [
      { type: 'tool-result', id: '1', name: 'f', output: '{"a":1}' },
      { type: 'tool-result', id: '2', name: 'f', output: 'bad', isError: true },
      { type: 'tool-result', id: '3', name: 'f', output: '{"e":1}', isError: true },
      {
        type: 'tool-result',
        id: '4',
        name: 'f',
        output: 'The execution was denied.',
        isError: true,
      },
      { type: 'tool-result', id: '5', name: 'f', output: 'x' },
    ]);
  });

  test('[llm-t47] refuses tools, outputs and parts it cannot send', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const refused = async (call: Promise<unknown>): Promise<string> => {
      const e = await call.catch((x: unknown) => x);
      assert.equal((e as DeveloperError).code, 'leyyo.llm.ai-sdk.unsupported');
      return String((e as DeveloperError).params['feature']);
    };
    const fn = { type: 'function', name: 'f', inputSchema: { type: 'object' } } as const;
    assert.equal(
      await refused(
        model.doGenerate({ prompt: [user], tools: [{ ...fn, inputExamples: [{ input: {} }] }] }),
      ),
      'the input examples of the tool f',
    );
    assert.equal(
      await refused(model.doGenerate({ prompt: [user], tools: [{ ...fn, strict: true }] })),
      'the strict mode of the tool f',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [user],
          responseFormat: { type: 'json', schema: { type: 'object' }, description: 'd' },
        }),
      ),
      'a description of the output',
    );
    assert.equal(
      await refused(model.doGenerate({ prompt: [user], providerOptions: { leyyo: { x: 1 } } })),
      'providerOptions.leyyo',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [
            user,
            {
              role: 'assistant',
              content: [
                {
                  type: 'tool-call',
                  toolCallId: '1',
                  toolName: 'search',
                  input: {},
                  providerExecuted: true,
                },
              ],
            },
          ],
        }),
      ),
      'a tool-call part of an assistant message',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [
            user,
            {
              role: 'assistant',
              content: [{ type: 'tool-call', toolCallId: '1', toolName: 'f', input: '[1]' }],
            },
          ],
        }),
      ),
      'an input of the tool f that is not an object',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [
            user,
            {
              role: 'tool',
              content: [{ type: 'tool-approval-response', approvalId: 'a', approved: true }],
            },
          ],
        }),
      ),
      'a tool approval',
    );
    assert.equal(
      await refused(
        model.doGenerate({
          prompt: [
            user,
            {
              role: 'tool',
              content: [
                {
                  type: 'tool-result',
                  toolCallId: '1',
                  toolName: 'f',
                  output: {
                    type: 'content',
                    value: [
                      { type: 'file', mediaType: 'image/png', data: { type: 'data', data: 'AA' } },
                    ],
                  },
                },
              ],
            },
          ],
        }),
      ),
      'a file in the result of the tool f',
    );
  });
});

describe('embedding model', () => {
  test('[llm-t48] embeds one value and many, with the tokens', async () => {
    const model = new LeyyoEmbeddingModel({ llm: 'mem' });
    const one = await embed({ model, value: 'red apple' });
    assert.equal(one.embedding.length, 8);
    assert.equal(one.usage.tokens, 2);
    const many = await embedMany({ model, values: ['red apple', 'green apple', 'car'] });
    assert.equal(many.embeddings.length, 3);
    testMatch.same(many.embeddings[0], one.embedding);
    assert.equal(model.modelId, 'memory-embed');
  });

  test('[llm-t49] passes the dimensions and the errors of the LLM', async () => {
    const model = new LeyyoEmbeddingModel({ llm, model: 'memory-embed' });
    const result = await model.doEmbed({ values: ['a b'], dimensions: 4 });
    assert.equal(result.embeddings[0]?.length, 4);
    const unknown = new LeyyoEmbeddingModel({ llm: 'mem', model: 'unknown' });
    const error = await testTool.rejectionOf(embed({ model: unknown, value: 'x', maxRetries: 0 }));
    assert.ok(error instanceof LlmRequestError);
    const refused = await testTool.rejectionOf(
      model.doEmbed({ values: ['a'], providerOptions: { leyyo: { x: 1 } } }),
    );
    assert.equal((refused as DeveloperError).code, 'leyyo.llm.ai-sdk.unsupported');
  });
});

describe('provider', () => {
  test('[llm-t50] gives the language and embedding models of the LLM, and no image models', async () => {
    assert.throws(() => new LeyyoProvider().languageModel('').modelId, DeveloperError);
    assert.equal(new LeyyoProvider().embeddingModel('x').modelId, 'x');
    const provider = new LeyyoProvider({ llm: 'mem' });
    const result = await generateText({ model: provider.languageModel(''), prompt: 'hi' });
    assert.equal(result.text, 'hi');
    assert.equal(provider.languageModel('memory').modelId, 'memory');
    assert.equal(provider.embeddingModel('').modelId, 'memory-embed');
    assert.throws(() => provider.imageModel('dall-e'), DeveloperError);
  });
});
