import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type {
  LanguageModelV4Message,
  LanguageModelV4StreamPart,
  LanguageModelV4ToolResultOutput,
} from '@ai-sdk/provider';
import { DeveloperError } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { setFlagsFromString } from 'node:v8';
import { runInNewContext } from 'node:vm';
import {
  LlmCancelledError,
  LlmMemory,
  LlmMemorySetup,
  LlmRequestError,
  llms,
  type LlmChatResponse,
  type LlmDelta,
  type LlmPrompt,
  type MemoryLlmData,
} from '@leyyo/llm';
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

describe('[2.1] language model', () => {
  it('[2.1.1] generates text with the system prompt, the finish reason and the usage', async () => {
    const result = await generateText({
      model: new LeyyoLanguageModel({ llm: 'mem' }),
      instructions: 'Be short.',
      prompt: 'hello there',
      maxOutputTokens: 5,
      temperature: 0.5,
      topP: 0.9,
    });
    expect(result.text).toBe('hello there');
    expect(result.finishReason).toBe('stop');
    expect(result.usage.inputTokens).toBe(4);
    expect(result.usage.outputTokens).toBe(2);
    expect(result.finalStep.response.modelId).toBe('memory');
    const prompt = llm.native.prompts[0];
    expect(prompt?.system).toBe('Be short.');
    expect(prompt?.maxTokens).toBe(5);
    expect(prompt?.temperature).toBe(0.5);
    expect(prompt?.topP).toBe(0.9);
  });

  it('[2.1.2] streams the text as it comes, then the finish reason and the usage', async () => {
    const result = streamText({
      model: new LeyyoLanguageModel({ llm, model: 'memory' }),
      prompt: 'one two three',
      stopSequences: ['three'],
    });
    const pieces: string[] = [];
    for await (const piece of result.textStream) {
      pieces.push(piece);
    }
    expect(pieces).toEqual(['one ', 'two ']);
    expect(await result.finishReason).toBe('stop');
    expect((await result.usage).outputTokens).toBe(2);
    expect(llm.native.prompts[0]?.stop).toEqual(['three']);
  });

  it('[2.1.3] runs the tools of the AI SDK and sends their results back', async () => {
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
    expect(result.steps).toHaveLength(2);
    expect(result.steps[0]?.finishReason).toBe('tool-calls');
    expect(result.steps[0]?.toolCalls[0]?.input).toEqual({ word: 'text' });
    expect(result.text).toBe('{"found":"text"}');
    const second = llm.native.prompts[1];
    expect(second?.messages[1]?.role).toBe('assistant');
    expect(second?.messages[2]).toEqual({
      role: 'tool',
      content: [
        {
          type: 'tool-result',
          id: result.steps[0]?.toolCalls[0]?.toolCallId,
          name: 'lookup',
          output: '{"found":"text"}',
        },
      ],
    });
  });

  it('[2.1.4] forces a tool by its name and streams the call', async () => {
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
    expect(calls.map((c) => [c.toolName, c.input])).toEqual([['second', { n: 0 }]]);
    expect(await result.finishReason).toBe('tool-calls');
    expect(llm.native.prompts[0]?.toolChoice).toEqual({ name: 'second' });
  });

  it('[2.1.5] gives structured output through the JSON response format', async () => {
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
    expect(result.output).toEqual({ name: 'text', size: 3 });
    expect(llm.native.prompts[0]?.output?.name).toBe('city');
  });

  it('[2.1.6] sends images inline and the messages of a chat', async () => {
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
    expect(llm.native.prompts[0]?.messages).toEqual([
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

  it('[2.1.7] lets the errors of the LLM through unchanged', async () => {
    const error = await testTool.rejectionOf(
      generateText({
        model: new LeyyoLanguageModel({ llm: 'mem', model: 'unknown' }),
        prompt: 'hi',
        maxRetries: 0,
      }),
    );
    expect(error).toBeInstanceOf(LlmRequestError);
    const controller = new AbortController();
    controller.abort();
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const cancelled = await testTool.rejectionOf(
      model.doGenerate({
        prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        abortSignal: controller.signal,
      }),
    );
    expect(cancelled).toBeInstanceOf(LlmCancelledError);
  });

  it('[2.1.8] refuses what a Leyyo request has no place for', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const refused = async (call: Promise<unknown>): Promise<string> => {
      const e = await call.catch((x: unknown) => x);
      expect(e).toBeInstanceOf(DeveloperError);
      expect((e as DeveloperError).code).toBe('leyyo.llm.ai-sdk.unsupported');
      return String((e as DeveloperError).params['feature']);
    };
    expect(await refused(model.doGenerate({ prompt: [user], topK: 3 }))).toBe('the setting topK');
    expect(await refused(model.doGenerate({ prompt: [user], reasoning: 'max' }))).toBe(
      'the reasoning effort max',
    );
    expect(await refused(model.doGenerate({ prompt: [user], headers: { 'X-Trace': '1' } }))).toBe(
      'headers',
    );
    expect(
      await refused(
        model.doGenerate({ prompt: [user, { role: 'system', content: 'late' }, user] }),
      ),
    ).toBe('a system message after the first message');
    expect(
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
    ).toBe('a file by a provider reference');
    expect(
      await refused(
        model.doGenerate({
          prompt: [user],
          tools: [{ type: 'provider', id: 'openai.web_search', name: 'search', args: {} }],
        }),
      ),
    ).toBe('the provider tool openai.web_search');
    expect(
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
    ).toBe('a reasoning-file part of an assistant message');
  });

  it('[2.1.9] fails the stream call before the first piece, and later as an error part', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem', model: 'unknown' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const error = await testTool.rejectionOf(model.doStream({ prompt: [user] }));
    expect(error).toBeInstanceOf(LlmRequestError);
    const ok = new LeyyoLanguageModel({ llm: 'mem' });
    const { stream } = await ok.doStream({ prompt: [user] });
    const parts = await partsOf(stream);
    expect(parts.map((p) => p.type)).toEqual([
      'stream-start',
      'text-start',
      'text-delta',
      'text-end',
      'response-metadata',
      'finish',
    ]);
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
    expect(last?.type).toBe('error');
    expect(last?.type === 'error' ? last.error : undefined).toBeInstanceOf(LlmCancelledError);
  });

  it('[2.1.10] takes the model of the LLM, and the LLM main when none is given', () => {
    expect(new LeyyoLanguageModel({ llm: 'mem' }).modelId).toBe('memory');
    expect(new LeyyoLanguageModel({ llm, model: 'other' }).modelId).toBe('other');
    expect(() => new LeyyoLanguageModel().llm).toThrow(DeveloperError);
  });

  it('[2.1.11] cancelling a stream aborts its request at once, also while a piece is pending', async () => {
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
    expect(types).toEqual(['stream-start', 'text-start', 'text-delta']);
    // The next read waits for a piece the provider never sends.
    void reader.read().catch(() => undefined);
    const signals = (stalling as StallingLlm).signals;
    expect(signals.at(-1)?.aborted).toBe(false);
    const cancelled = await Promise.race([
      reader.cancel().then(() => 'cancelled'),
      new Promise((resolve) => setTimeout(resolve, 1000, 'hung')),
    ]);
    expect(cancelled).toBe('cancelled');
    expect(signals.at(-1)?.aborted).toBe(true);
    await stalling.close();
  });

  it('[2.1.12] a stream dropped unread aborts its request once it is collected', async () => {
    const gc = gcOf();
    const stalling = StallingLlm.stalling('dropped').configure({ model: 'memory' }).attach();
    await stalling.connect();
    const model = new LeyyoLanguageModel({ llm: 'dropped' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    await (async () => {
      await model.doStream({ prompt: [user] });
    })();
    const signals = (stalling as StallingLlm).signals;
    expect(signals).toHaveLength(1);
    await vi.waitFor(
      async () => {
        gc();
        await new Promise((resolve) => setTimeout(resolve, 10));
        expect(signals[0]?.aborted).toBe(true);
      },
      { timeout: 3000, interval: 20 },
    );
    await stalling.close();
  });
});

describe('[2.4] files and reasoning', () => {
  it('[2.4.1] sends files inline and by URL, and texts as files', async () => {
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
    expect(sent).toEqual([
      { type: 'text', text: 'read' },
      { type: 'file', mediaType: 'application/pdf', name: 'a.pdf', data: 'AQID' },
      { type: 'file', mediaType: 'text/plain', data: 'aGk=' },
      { type: 'image', mediaType: 'image/png', url: 'https://example.com/a.png' },
    ]);
  });

  it('[2.4.2] sends reasoning back with its signature', async () => {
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
    expect(typeof sent === 'string' ? undefined : sent?.[0]).toEqual({
      type: 'reasoning',
      text: 'hm',
      signature: 'sig',
    });
  });
  it('[2.4.3] gives reasoning with its signature, the usage of the cache and the effort', async () => {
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
    expect(chat.mock.calls[0]?.[0].reasoning).toEqual({ effort: 'high' });
    expect(result.content).toEqual([
      { type: 'reasoning', text: 'hm', providerMetadata: { leyyo: { signature: 'sig' } } },
      { type: 'text', text: 'yes' },
    ]);
    expect(result.usage).toEqual({
      inputTokens: { total: 10, noCache: 5, cacheRead: 4, cacheWrite: 1 },
      outputTokens: { total: 6, text: 4, reasoning: 2 },
    });
    await model.doGenerate({ prompt: [user], reasoning: 'none' });
    expect(chat.mock.calls[1]?.[0].reasoning).toBeUndefined();
  });

  it('[2.4.4] streams reasoning, then the text, and ends the reasoning with its signature', async () => {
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
    expect(parts.slice(1, 6)).toEqual([
      { type: 'reasoning-start', id: 'reasoning-0' },
      { type: 'reasoning-delta', id: 'reasoning-0', delta: 'hm' },
      { type: 'text-start', id: 'text-0' },
      { type: 'text-delta', id: 'text-0', delta: 'yes' },
      { type: 'text-end', id: 'text-0' },
    ]);
    expect(parts[6]).toEqual({
      type: 'reasoning-end',
      id: 'reasoning-0',
      providerMetadata: { leyyo: { signature: 'sig' } },
    });
  });
  it('[2.4.5] sends file parts of an audio type as recordings; a driver without them refuses', async () => {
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
    expect(chat.mock.calls[0]?.[0].messages[0]?.content).toEqual([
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
    expect(e).toBeInstanceOf(DeveloperError);
    expect((e as DeveloperError).code).toBe('leyyo.llm.not-supported');
    await deaf.close();
  });
});

describe('[2.5] tool results and settings', () => {
  it('[2.5.1] sends every kind of tool result as text', async () => {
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
    expect(request?.system).toBe('a\n\nb');
    expect(request?.output).toEqual({ schema: { type: 'object' } });
    expect(request?.messages[1]?.content).toEqual([
      { type: 'tool-call', id: '1', name: 'f', input: { a: 1 } },
      { type: 'tool-call', id: '2', name: 'f', input: {} },
    ]);
    expect(request?.messages[2]?.content).toEqual([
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

  it('[2.5.2] refuses tools, outputs and parts it cannot send', async () => {
    const model = new LeyyoLanguageModel({ llm: 'mem' });
    const user: LanguageModelV4Message = { role: 'user', content: [{ type: 'text', text: 'hi' }] };
    const refused = async (call: Promise<unknown>): Promise<string> => {
      const e = await call.catch((x: unknown) => x);
      expect((e as DeveloperError).code).toBe('leyyo.llm.ai-sdk.unsupported');
      return String((e as DeveloperError).params['feature']);
    };
    const fn = { type: 'function', name: 'f', inputSchema: { type: 'object' } } as const;
    expect(
      await refused(
        model.doGenerate({ prompt: [user], tools: [{ ...fn, inputExamples: [{ input: {} }] }] }),
      ),
    ).toBe('the input examples of the tool f');
    expect(
      await refused(model.doGenerate({ prompt: [user], tools: [{ ...fn, strict: true }] })),
    ).toBe('the strict mode of the tool f');
    expect(
      await refused(
        model.doGenerate({
          prompt: [user],
          responseFormat: { type: 'json', schema: { type: 'object' }, description: 'd' },
        }),
      ),
    ).toBe('a description of the output');
    expect(
      await refused(model.doGenerate({ prompt: [user], providerOptions: { leyyo: { x: 1 } } })),
    ).toBe('providerOptions.leyyo');
    expect(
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
    ).toBe('a tool-call part of an assistant message');
    expect(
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
    ).toBe('an input of the tool f that is not an object');
    expect(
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
    ).toBe('a tool approval');
    expect(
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
    ).toBe('a file in the result of the tool f');
  });
});

describe('[2.2] embedding model', () => {
  it('[2.2.1] embeds one value and many, with the tokens', async () => {
    const model = new LeyyoEmbeddingModel({ llm: 'mem' });
    const one = await embed({ model, value: 'red apple' });
    expect(one.embedding).toHaveLength(8);
    expect(one.usage.tokens).toBe(2);
    const many = await embedMany({ model, values: ['red apple', 'green apple', 'car'] });
    expect(many.embeddings).toHaveLength(3);
    expect(many.embeddings[0]).toEqual(one.embedding);
    expect(model.modelId).toBe('memory-embed');
  });

  it('[2.2.2] passes the dimensions and the errors of the LLM', async () => {
    const model = new LeyyoEmbeddingModel({ llm, model: 'memory-embed' });
    const result = await model.doEmbed({ values: ['a b'], dimensions: 4 });
    expect(result.embeddings[0]).toHaveLength(4);
    const unknown = new LeyyoEmbeddingModel({ llm: 'mem', model: 'unknown' });
    const error = await testTool.rejectionOf(embed({ model: unknown, value: 'x', maxRetries: 0 }));
    expect(error).toBeInstanceOf(LlmRequestError);
    const refused = await testTool.rejectionOf(
      model.doEmbed({ values: ['a'], providerOptions: { leyyo: { x: 1 } } }),
    );
    expect((refused as DeveloperError).code).toBe('leyyo.llm.ai-sdk.unsupported');
  });
});

describe('[2.3] provider', () => {
  it('[2.3.1] gives the language and embedding models of the LLM, and no image models', async () => {
    expect(() => new LeyyoProvider().languageModel('').modelId).toThrow(DeveloperError);
    expect(new LeyyoProvider().embeddingModel('x').modelId).toBe('x');
    const provider = new LeyyoProvider({ llm: 'mem' });
    const result = await generateText({ model: provider.languageModel(''), prompt: 'hi' });
    expect(result.text).toBe('hi');
    expect(provider.languageModel('memory').modelId).toBe('memory');
    expect(provider.embeddingModel('').modelId).toBe('memory-embed');
    expect(() => provider.imageModel('dall-e')).toThrow(DeveloperError);
  });
});
