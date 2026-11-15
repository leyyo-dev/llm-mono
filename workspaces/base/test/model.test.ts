import { afterEach, describe, expect, it, vi } from 'vitest';
import { DeveloperError, Injectable, logger, ValidationError } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { z } from '@leyyo/rule-zod';
import {
  InjectLlm,
  LLM_DEFAULT_PING_TIMEOUT_MS,
  LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS,
  LLM_DEFAULT_TIMEOUT_MS,
  LlmCancelledError,
  LlmHost,
  LlmOutputError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmStepLimitError,
  LlmTimeoutError,
  LlmUnavailableError,
  llmMetrics,
  llms,
  type LlmChatRequest,
  type LlmChunk,
  type LlmBase,
  type LlmReply,
  type LlmToolHandler,
} from '@leyyo/llm';
import { fakeLibraryError, FakeLlm, OtherLlm, textReply } from './fake.ts';

/** A config token; the fake driver has no config. */
const FAKE_CONFIG = 'leyyo.llm.fake.FakeConfig';

/** Every chunk of a stream. */
async function chunksOf(stream: AsyncIterable<LlmChunk>): Promise<LlmChunk[]> {
  const chunks: LlmChunk[] = [];
  for await (const chunk of stream) {
    chunks.push(chunk);
  }
  return chunks;
}

/** An open fake model with the default model `fake-1`. */
async function opened(name?: string, timeoutMs?: number): Promise<FakeLlm> {
  const llm = FakeLlm.create(name)
    .configure({ model: 'fake-1', ...(timeoutMs === undefined ? {} : { timeoutMs }) })
    .attach();
  await llm.connect();
  return llm;
}

const HELLO: LlmChatRequest = { messages: [{ role: 'user', content: 'Hello' }] };

afterEach(() => {
  llms.$testReset();
  vi.restoreAllMocks();
});

describe('[3.1] pool', () => {
  it('[3.1.3] gets a model typed by its class, and checks the class', () => {
    const main = FakeLlm.create('main').configure({}).attach();
    expect(llms.get(FakeLlm, 'main')).toBe(main);
    expect(testTool.codeOf(() => llms.get(OtherLlm, 'main'))).toBe('leyyo.llm.wrong-class');
  });
});

describe('[3.2] setup', () => {
  it('[3.2.2] each method is called once', () => {
    expect(testTool.codeOf(() => FakeLlm.create('a').configure({}).configure({}))).toBe(
      'leyyo.llm.repeated-option',
    );
    expect(testTool.codeOf(() => FakeLlm.create('b').native({}).native({}))).toBe(
      'leyyo.llm.repeated-option',
    );
  });

  it('[3.2.3] .configure() is required; .native() gives the library options under the options', () => {
    expect(testTool.codeOf(() => FakeLlm.create('a').native({}).attach())).toBe(
      'leyyo.llm.missing-options',
    );
    expect(testTool.codeOf(() => FakeLlm.create('b').configure(FAKE_CONFIG).attach())).toBe(
      'leyyo.llm.no-config',
    );
    const llm = FakeLlm.create('c')
      .native({ label: 'mine', model: 'native' })
      .configure({ model: 'm', embeddingModel: 'e' })
      .attach();
    expect(llm.$leyyo.options()).toEqual({ model: 'm', embeddingModel: 'e' });
    expect(llm.$leyyo.library).toEqual({ label: 'mine', model: 'native' });
    expect([llm.model, llm.embeddingModel]).toEqual(['m', 'e']);
    expect(llm.libraryOptions()).toEqual({ label: 'mine', model: 'm' });
    const plain = FakeLlm.create('d').configure({}).attach();
    expect(plain.libraryOptions()).toEqual({ label: 'default' });
  });

  it('[3.2.4] maxTokens and timeoutMs are positive integers', () => {
    expect(testTool.codeOf(() => FakeLlm.create('a').configure({ maxTokens: 0 }).attach())).toBe(
      'leyyo.llm.invalid-options',
    );
    expect(testTool.codeOf(() => FakeLlm.create('b').configure({ timeoutMs: 1.5 }).attach())).toBe(
      'leyyo.llm.invalid-options',
    );
  });
});

describe('[3.3] host', () => {
  it('[3.3.3] a model that cannot open stops the bootstrap with a mapped error', async () => {
    const llm = FakeLlm.create('broken').configure({}).attach();
    llm.failOpen = fakeLibraryError('other', 'refused');
    const error = await testTool.rejectionOf(new LlmHost().connect());
    expect(error).toBeInstanceOf(LlmProviderError);
    expect((error as LlmProviderError).params).toMatchObject({ llm: 'broken', op: 'connect' });
  });
});

describe('[3.4] calls and errors', () => {
  it('[3.4.1] runs nothing before connect', async () => {
    const llm = FakeLlm.create().configure({ model: 'm' }).attach();
    await expect(llm.chat(HELLO)).rejects.toThrow(LlmUnavailableError);
    await expect(chunksOf(llm.stream(HELLO))).rejects.toThrow(LlmUnavailableError);
    expect(testTool.codeOf(() => llm.native)).toBe('leyyo.llm.not-open');
  });

  it('[3.4.2] maps the errors of the library, the original as the cause', async () => {
    const llm = await opened();
    const original = fakeLibraryError('quota', 'too many requests');
    llm.native.next = original;
    const error = await testTool.rejectionOf(llm.chat(HELLO));
    expect(error).toBeInstanceOf(LlmQuotaError);
    expect((error as LlmQuotaError).params).toMatchObject({ llm: 'main', op: 'chat' });
    expect((error as LlmQuotaError).$causes).toContain(original);
  });

  it('[3.4.3] an unknown error is LlmProviderError; an error of the platform stays', () => {
    const llm = FakeLlm.create().configure({}).attach();
    expect(llm.mapError(fakeLibraryError('other'))).toBeInstanceOf(LlmProviderError);
    const own = new LlmRequestError({ llm: 'x', op: 'y' });
    expect(llm.mapError(own)).toBe(own);
    const developer = new DeveloperError('x.y', 'z');
    expect(llm.mapError(developer)).toBe(developer);
  });

  it('[3.4.4] a call longer than timeoutMs is LlmTimeoutError, and its signal aborts', async () => {
    const llm = await opened('slow', 20);
    let seen: AbortSignal | undefined;
    llm.native.hold = (signal) => {
      seen = signal;
      return new Promise(() => undefined);
    };
    const error = await testTool.rejectionOf(llm.chat(HELLO));
    expect(error).toBeInstanceOf(LlmTimeoutError);
    expect((error as LlmTimeoutError).params).toMatchObject({ op: 'chat', timeoutMs: 20 });
    expect(seen?.aborted).toBe(true);
    llm.native.hold = undefined;
    expect((await llm.chat(HELLO)).text).toBe('ok');
  });

  it("[3.4.5] the caller's signal cancels a call", async () => {
    const llm = await opened();
    const controller = new AbortController();
    llm.native.hold = () => new Promise(() => undefined);
    const pending = testTool.rejectionOf(llm.chat({ ...HELLO, signal: controller.signal }));
    controller.abort();
    expect(await pending).toBeInstanceOf(LlmCancelledError);
    const aborted = AbortSignal.abort();
    llm.native.hold = undefined;
    await expect(llm.chat({ ...HELLO, signal: aborted })).rejects.toThrow(LlmCancelledError);
  });

  it('[3.4.6] the driver gets the defaults, the content as parts, the tool choice', async () => {
    const llm = FakeLlm.create().configure({ model: 'fake-1', maxTokens: 50 }).attach();
    await llm.connect();
    await llm.chat({ ...HELLO, system: 'Be short', temperature: 0, topP: 0.5, stop: ['x'] });
    llm.native.replies.push(textReply('{}'));
    await llm.chat({
      ...HELLO,
      model: 'fake-2',
      maxTokens: 10,
      tools: [{ name: 'a', description: 'A' }],
      output: { schema: { type: 'object' } },
    });
    const [first, second] = llm.native.prompts;
    expect(first).toMatchObject({
      model: 'fake-1',
      system: 'Be short',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
      tools: [],
      toolChoice: 'none',
      maxTokens: 50,
      temperature: 0,
      topP: 0.5,
      stop: ['x'],
    });
    expect(second).toMatchObject({
      model: 'fake-2',
      maxTokens: 10,
      toolChoice: 'auto',
      output: { name: 'output', schema: { type: 'object' } },
    });
  });
});

describe('[3.5] answers', () => {
  it('[3.5.1] the answer joins its text and lists its tool calls', async () => {
    const llm = await opened();
    llm.native.replies.push({
      model: 'fake-1',
      content: [
        { type: 'text', text: 'Let me ' },
        { type: 'text', text: 'look.' },
        { type: 'tool-call', id: 'c1', name: 'find', input: { q: 'x' } },
      ],
      finish: 'tool-calls',
      usage: { inputTokens: 4, outputTokens: 2 },
    });
    const response = await llm.chat(HELLO);
    expect(response.text).toBe('Let me look.');
    expect(response.toolCalls).toEqual([{ id: 'c1', name: 'find', input: { q: 'x' } }]);
    expect(response.message.role).toBe('assistant');
    expect(response.output).toBeUndefined();
  });

  it('[3.5.2] structured output is parsed, also inside a code fence', async () => {
    const llm = await opened();
    const output = { schema: { type: 'object' } } as const;
    llm.native.replies.push(textReply('{"a":1}'), textReply('```json\n{"b":2}\n```'));
    expect((await llm.chat({ ...HELLO, output })).output).toEqual({ a: 1 });
    expect((await llm.chat({ ...HELLO, output })).output).toEqual({ b: 2 });
  });

  it('[3.5.3] structured output that is not JSON is LlmOutputError', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('Sure! Here it is'));
    const error = await testTool.rejectionOf(
      llm.chat({ ...HELLO, output: { schema: { type: 'object' } } }),
    );
    expect(error).toBeInstanceOf(LlmOutputError);
    expect((error as LlmOutputError).params).toMatchObject({ model: 'fake-1', finish: 'stop' });
  });

  it('[3.5.4] a stream gives the text chunks and the whole answer', async () => {
    const llm = await opened();
    llm.native.deltas = [
      { type: 'text', text: 'Hel' },
      { type: 'text', text: '' },
      { type: 'text', text: 'lo' },
      { type: 'reply', reply: textReply('Hello') },
    ];
    const chunks = await chunksOf(llm.stream(HELLO));
    expect(chunks.slice(0, 2)).toEqual([
      { type: 'text', text: 'Hel' },
      { type: 'text', text: 'lo' },
    ]);
    expect(chunks[2]).toMatchObject({ type: 'done', response: { text: 'Hello' } });
  });

  it('[3.5.5] a stream without a whole answer is LlmProviderError', async () => {
    const llm = await opened();
    llm.native.deltas = [{ type: 'text', text: 'Hel' }];
    await expect(chunksOf(llm.stream(HELLO))).rejects.toThrow(LlmProviderError);
  });

  it('[3.5.6] a stream waits streamIdleTimeoutMs for each chunk; errors are mapped', async () => {
    const llm = FakeLlm.create('slow')
      .configure({ model: 'fake-1', streamIdleTimeoutMs: 20 })
      .attach();
    await llm.connect();
    llm.native.hold = (signal) =>
      new Promise((resolve) => {
        setTimeout(resolve, 10);
        signal.addEventListener('abort', () => undefined);
      });
    llm.native.deltas = [
      { type: 'text', text: 'a' },
      { type: 'text', text: 'b' },
      { type: 'text', text: 'c' },
      { type: 'reply', reply: textReply('abc') },
    ];
    expect(await chunksOf(llm.stream(HELLO))).toHaveLength(4);
    llm.native.hold = () => new Promise(() => undefined);
    await expect(chunksOf(llm.stream(HELLO))).rejects.toThrow(LlmTimeoutError);
    llm.native.hold = undefined;
    llm.native.deltas = undefined;
    llm.native.next = fakeLibraryError('quota');
    await expect(chunksOf(llm.stream(HELLO))).rejects.toThrow(LlmQuotaError);
    const controller = new AbortController();
    controller.abort();
    await expect(chunksOf(llm.stream({ ...HELLO, signal: controller.signal }))).rejects.toThrow(
      LlmCancelledError,
    );
  });
});

describe('[3.6] tool loop', () => {
  /** A reply calling tools. */
  const calling = (...names: string[]): Parameters<FakeLlm['native']['replies']['push']>[0] => ({
    model: 'fake-1',
    content: names.map((name, index) => ({
      type: 'tool-call',
      id: `c${String(index)}`,
      name,
      input: { n: index },
    })),
    finish: 'tool-calls',
    usage: { inputTokens: 1, outputTokens: 1 },
  });

  it('[3.6.1] runs the tools until the model answers, results going back', async () => {
    const llm = await opened();
    llm.native.replies.push(calling('add', 'fail', 'json'), textReply('done'));
    const result = await llm.run({
      ...HELLO,
      toolChoice: 'required',
      tools: [
        { name: 'add', description: 'Adds', execute: (input) => `added ${String(input['n'])}` },
        {
          name: 'fail',
          description: 'Fails',
          execute: () => {
            throw fakeLibraryError('other', 'broken');
          },
        },
        { name: 'json', description: 'Gives JSON', execute: () => Promise.resolve({ ok: true }) },
      ],
    });
    expect(result.response.text).toBe('done');
    expect(result.steps).toHaveLength(2);
    expect(result.usage).toEqual({ inputTokens: 4, outputTokens: 2 });
    expect(result.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant']);
    expect(result.messages[2]?.content).toEqual([
      { type: 'tool-result', id: 'c0', name: 'add', output: 'added 0' },
      { type: 'tool-result', id: 'c1', name: 'fail', output: 'The tool failed.', isError: true },
      { type: 'tool-result', id: 'c2', name: 'json', output: '{"ok":true}' },
    ]);
    expect(llm.native.prompts.map((p) => p.toolChoice)).toEqual(['required', 'auto']);
    expect(llm.native.prompts[0]?.tools[0]).toEqual({ name: 'add', description: 'Adds' });
  });

  it('[3.6.2] a call of a tool without code ends the loop', async () => {
    const llm = await opened();
    llm.native.replies.push(calling('ask'));
    const result = await llm.run({
      ...HELLO,
      tools: [{ name: 'ask', description: 'Asks the user' }],
    });
    expect(result.steps).toHaveLength(1);
    expect(result.response.toolCalls[0]?.name).toBe('ask');
  });

  it('[3.6.3] the loop stops at maxSteps', async () => {
    const llm = await opened();
    llm.native.replies.push(calling('add'), calling('add'));
    const error = await testTool.rejectionOf(
      llm.run({
        ...HELLO,
        maxSteps: 2,
        tools: [{ name: 'add', description: 'Adds', execute: () => undefined }],
      }),
    );
    expect(error).toBeInstanceOf(LlmStepLimitError);
    expect((error as LlmStepLimitError).params).toMatchObject({ maxSteps: 2 });
  });

  it('[3.6.4] maxSteps is 1 to 100 and execute a function', async () => {
    const llm = await opened();
    expect(await testTool.rejectionCodeOf(llm.run({ ...HELLO, tools: [], maxSteps: 0 }))).toBe(
      'leyyo.llm.invalid-request',
    );
    const broken = { name: 'a', description: 'A', execute: 'no' } as never;
    expect(await testTool.rejectionCodeOf(llm.run({ ...HELLO, tools: [broken] }))).toBe(
      'leyyo.llm.invalid-request',
    );
  });
});

describe('[3.7] embeddings', () => {
  it('[3.7.1] gives the vectors of the default embedding model', async () => {
    const llm = FakeLlm.create().configure({ embeddingModel: 'emb' }).attach();
    await llm.connect();
    llm.native.vectors = [
      [1, 2],
      [3, 4],
    ];
    const response = await llm.embed({ inputs: ['a', 'b'], dimensions: 2 });
    expect(response).toEqual({
      model: 'emb',
      vectors: [
        [1, 2],
        [3, 4],
      ],
      inputTokens: 2,
    });
    expect(llm.native.calls).toEqual(['embed emb']);
  });

  it('[3.7.2] a wrong number of vectors is LlmProviderError', async () => {
    const llm = FakeLlm.create().configure({ embeddingModel: 'emb' }).attach();
    await llm.connect();
    llm.native.vectors = [[1]];
    await expect(llm.embed({ inputs: ['a', 'b'] })).rejects.toThrow(LlmProviderError);
  });

  it('[3.7.3] checks the request and whether the provider makes embeddings', async () => {
    const llm = FakeLlm.create().configure({ embeddingModel: 'emb' }).attach();
    await llm.connect();
    expect(await testTool.rejectionCodeOf(llm.embed({ inputs: [] }))).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await testTool.rejectionCodeOf(llm.embed({ inputs: [''] }))).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await testTool.rejectionCodeOf(llm.embed({ inputs: ['a'], dimensions: 0 }))).toBe(
      'leyyo.llm.invalid-request',
    );
    const unnamed = FakeLlm.create('none').configure({}).attach();
    expect(await testTool.rejectionCodeOf(unnamed.embed({ inputs: ['a'] }))).toBe(
      'leyyo.llm.no-model',
    );
    const without = FakeLlm.create('without').configure({ hasEmbeddings: false }).attach();
    expect(await testTool.rejectionCodeOf(without.embed({ model: 'x', inputs: ['a'] }))).toBe(
      'leyyo.llm.no-embeddings',
    );
  });
});

describe('[3.8] checks of the request', () => {
  it('[3.8.1] a chat needs a model and messages starting from the user', async () => {
    const unnamed = FakeLlm.create('none').configure({}).attach();
    expect(await testTool.rejectionCodeOf(unnamed.chat(HELLO))).toBe('leyyo.llm.no-model');
    const llm = await opened();
    const invalid = (request: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(llm.chat(request as LlmChatRequest));
    expect(await invalid({ messages: [] })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ messages: [{ role: 'assistant', content: 'Hi' }] })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ messages: [{ role: 'system', content: 'Hi' }] })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ messages: [{ role: 'user', content: [] }] })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ ...HELLO, system: 1 })).toBe('leyyo.llm.invalid-request');
  });

  it('[3.8.2] every part is of its role and well formed', async () => {
    const llm = await opened();
    const invalid = (content: unknown, role = 'user'): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({
          messages: [{ role: 'user', content: 'Hi' }, { role, content } as never],
        }),
      );
    expect(await invalid([{ type: 'tool-call', id: 'a', name: 'b', input: {} }])).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid([{ type: 'text' }])).toBe('leyyo.llm.invalid-request');
    expect(await invalid([{ type: 'image', mediaType: 'text/plain', data: 'x' }])).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid([{ type: 'tool-call', id: 'a', name: 'b' }], 'assistant')).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid([{ type: 'tool-result', id: 'a', name: 'b' }], 'tool')).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid([null])).toBe('leyyo.llm.invalid-request');
    expect(
      await invalid([{ type: 'image', mediaType: 'image/png', data: 'iVBORw0KGgo=' }]),
    ).toBeUndefined();
  });

  it('[3.8.3] tools, the tool choice and the sampling options are checked', async () => {
    const llm = await opened();
    const invalid = (extra: Record<string, unknown>): Promise<string | undefined> =>
      testTool.rejectionCodeOf(llm.chat({ ...HELLO, ...extra }));
    const tool = { name: 'a', description: 'A' };
    expect(await invalid({ tools: [{ name: 'a b', description: 'A' }] })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ tools: [{ name: 'a', description: '' }] })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ tools: [{ ...tool, parameters: { type: 'string' } }] })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ tools: [tool, tool] })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ toolChoice: 'always' })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ toolChoice: 'required' })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ tools: [tool], toolChoice: { name: 'b' } })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ maxTokens: 0 })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ temperature: 3 })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ topP: 0 })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ stop: [''] })).toBe('leyyo.llm.invalid-request');
    expect(await invalid({ output: { name: 'a b', schema: { type: 'object' } } })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ output: { schema: { type: 'array' } } })).toBe(
      'leyyo.llm.invalid-request',
    );
    expect(await invalid({ tools: [tool], toolChoice: { name: 'a' } })).toBeUndefined();
  });
});

describe('[3.9] injection', () => {
  it('[3.9.1] injects a model by its name and by its class', () => {
    @Injectable()
    class ChatService {
      @InjectLlm() accessor main!: LlmBase;
      @InjectLlm('summary') accessor summary!: LlmBase;
      @InjectLlm(FakeLlm, 'summary') accessor typed!: FakeLlm;
      @InjectLlm(OtherLlm, 'summary') accessor wrong!: OtherLlm;
    }
    const service = new ChatService();
    const main = FakeLlm.create().configure({}).attach();
    const summary = FakeLlm.create('summary').configure({}).attach();
    expect(service.main).toBe(main);
    expect(service.summary).toBe(summary);
    expect(service.typed).toBe(summary);
    expect(testTool.codeOf(() => service.wrong)).toBe('leyyo.llm.wrong-class');
  });
});

describe('[3.10] images and files', () => {
  it('[3.10.1] images by URL and files go only to a driver that takes them', async () => {
    const plain = await opened('plain');
    const url = { type: 'image', url: 'https://example.com/a.png' } as const;
    const pdf = { type: 'file', mediaType: 'application/pdf', data: 'JVBERi0=' } as const;
    const ask = (llm: LlmBase, part: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({
          messages: [{ role: 'user', content: [{ type: 'text', text: 'See' }, part] }],
        } as LlmChatRequest),
      );
    expect(await ask(plain, url)).toBe('leyyo.llm.not-supported');
    expect(await ask(plain, pdf)).toBe('leyyo.llm.not-supported');
    const able = FakeLlm.create('able')
      .configure({
        model: 'fake-1',
        takes: { imageUrls: true, fileTypes: ['application/pdf', 'text/*'], fileUrls: true },
      })
      .attach();
    await able.connect();
    expect(await ask(able, url)).toBeUndefined();
    expect(await ask(able, pdf)).toBeUndefined();
    const csv = { type: 'file', mediaType: 'text/csv', data: 'YQ==', name: 'a.csv' };
    expect(await ask(able, csv)).toBeUndefined();
    expect(await ask(able, { type: 'file', mediaType: 'image/png', data: 'AAAA' })).toBe(
      'leyyo.llm.not-supported',
    );
    const linked = { type: 'file', mediaType: 'application/pdf', url: 'https://x.io/a.pdf' };
    expect(await ask(able, linked)).toBeUndefined();
    expect(able.native.prompts.at(-1)?.messages[0]?.content[1]).toEqual(linked);
    const unlinked = FakeLlm.create('unlinked')
      .configure({ model: 'fake-1', takes: { fileTypes: ['application/pdf'] } })
      .attach();
    await unlinked.connect();
    expect(await ask(unlinked, linked)).toBe('leyyo.llm.not-supported');
  });

  it('[3.10.2] image and file parts are well formed', async () => {
    const llm = FakeLlm.create('formed')
      .configure({
        model: 'fake-1',
        takes: { imageUrls: true, fileTypes: ['*/*'], fileUrls: true },
      })
      .attach();
    await llm.connect();
    const ask = (part: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({ messages: [{ role: 'user', content: [part] }] } as LlmChatRequest),
      );
    for (const part of [
      { type: 'image', url: 'not a url' },
      { type: 'image', url: 'ftp://example.com/a.png' },
      { type: 'image', url: 'https://example.com/a.png', data: 'AAAA' },
      { type: 'image', url: 'https://example.com/a.png', mediaType: 'text/plain' },
      { type: 'image', data: 'AAAA' },
      { type: 'file', data: 'AAAA' },
      { type: 'file', mediaType: 'application/pdf' },
      { type: 'file', mediaType: 'application/pdf', data: 'AAAA', url: 'https://x.io/a.pdf' },
      { type: 'file', mediaType: 'application/pdf', data: '' },
      { type: 'file', mediaType: 'application/pdf', data: 'AAAA', name: '' },
    ]) {
      expect(await ask(part)).toBe('leyyo.llm.invalid-request');
    }
    expect(
      await ask({ type: 'image', url: 'https://example.com/a', mediaType: 'image/png' }),
    ).toBeUndefined();
    const fileOfModel = {
      messages: [
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: [{ type: 'file', mediaType: 'text/plain', data: 'YQ==' }] },
      ],
    } as unknown as LlmChatRequest;
    expect(await testTool.rejectionCodeOf(llm.chat(fileOfModel))).toBe('leyyo.llm.invalid-request');
  });
});

describe('[3.11] reasoning and prompt caching', () => {
  it('[3.11.1] reasoning and caching go only to a driver that takes them', async () => {
    const plain = await opened('plain');
    expect(
      await testTool.rejectionCodeOf(plain.chat({ ...HELLO, reasoning: { effort: 'low' } })),
    ).toBe('leyyo.llm.not-supported');
    expect(await testTool.rejectionCodeOf(plain.chat({ ...HELLO, promptCache: true }))).toBe(
      'leyyo.llm.not-supported',
    );
    expect(
      await testTool.rejectionCodeOf(plain.chat({ ...HELLO, promptCache: false })),
    ).toBeUndefined();
    const effort = FakeLlm.create('effort')
      .configure({ model: 'fake-1', takes: { reasoning: true, cache: true } })
      .attach();
    await effort.connect();
    const asked: LlmChatRequest = { ...HELLO, reasoning: { effort: 'high' }, promptCache: true };
    expect(await testTool.rejectionCodeOf(effort.chat(asked))).toBeUndefined();
    expect(effort.native.prompts.at(-1)).toMatchObject({
      reasoning: { effort: 'high' },
      promptCache: true,
    });
    expect(
      await testTool.rejectionCodeOf(effort.chat({ ...HELLO, reasoning: { budgetTokens: 2048 } })),
    ).toBe('leyyo.llm.not-supported');
    const budget = FakeLlm.create('budget')
      .configure({ model: 'fake-1', takes: { reasoning: true, budget: true } })
      .attach();
    await budget.connect();
    expect(
      await testTool.rejectionCodeOf(budget.chat({ ...HELLO, reasoning: { budgetTokens: 2048 } })),
    ).toBeUndefined();
    for (const reasoning of [
      { effort: 'extreme' },
      { budgetTokens: 100 },
      { budgetTokens: 2048.5 },
      { effort: 'low', budgetTokens: 2048 },
    ]) {
      const request = { ...HELLO, reasoning } as unknown as LlmChatRequest;
      expect(await testTool.rejectionCodeOf(budget.chat(request))).toBe(
        'leyyo.llm.invalid-request',
      );
    }
    expect(budget.budgetFor({ effort: 'low' })).toBe(1024);
    expect(budget.budgetFor({})).toBe(4096);
    expect(budget.budgetFor({ budgetTokens: 3000 })).toBe(3000);
  });

  it('[3.11.2] the reasoning of the answer is joined, streamed and kept in its message', async () => {
    const llm = await opened();
    const reply: LlmReply = {
      model: 'fake-1',
      content: [
        { type: 'reasoning', text: 'First ', signature: 'sig' },
        { type: 'reasoning', text: 'second' },
        { type: 'text', text: 'Answer' },
      ],
      finish: 'stop',
      usage: { inputTokens: 4, outputTokens: 9, reasoningTokens: 5, cachedInputTokens: 0 },
    };
    llm.native.replies.push(reply);
    const response = await llm.chat(HELLO);
    expect(response.reasoning).toBe('First second');
    expect(response.text).toBe('Answer');
    expect(response.message.content[0]).toEqual({
      type: 'reasoning',
      text: 'First ',
      signature: 'sig',
    });
    expect(response.usage).toEqual({ inputTokens: 4, outputTokens: 9, reasoningTokens: 5 });
    const next = await llm.chat({
      messages: [...HELLO.messages, response.message, { role: 'user', content: 'Go on' }],
    });
    expect(next.text).toBe('ok');
    expect(next.reasoning).toBeUndefined();
    llm.native.replies.push(reply);
    const chunks = await chunksOf(llm.stream(HELLO));
    expect(chunks.slice(0, 3)).toEqual([
      { type: 'reasoning', text: 'First ' },
      { type: 'reasoning', text: 'second' },
      { type: 'text', text: 'Answer' },
    ]);
    expect(chunks.at(-1)).toMatchObject({ type: 'done', response: { reasoning: 'First second' } });
  });
});

describe('[3.12] zod schemas', () => {
  const Weather = z.object({
    city: z.string().describe('The city'),
    days: z.number().int().min(1),
  });

  it('[3.12.1] tools and structured output take a zod schema, sent as JSON Schema', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('{"city":"Paris","days":2}'));
    const response = await llm.chat({
      ...HELLO,
      tools: [{ name: 'weather', description: 'The weather', parameters: Weather }],
      output: { schema: Weather },
    });
    expect(response.output).toEqual({ city: 'Paris', days: 2 });
    const prompt = llm.native.prompts.at(-1);
    const json = {
      type: 'object',
      properties: {
        city: { type: 'string', description: 'The city' },
        days: { type: 'integer', minimum: 1, maximum: Number.MAX_SAFE_INTEGER },
      },
      required: ['city', 'days'],
      additionalProperties: false,
    };
    expect(prompt?.tools[0]?.parameters).toEqual(json);
    expect(prompt?.output).toEqual({ name: 'output', schema: json });
    expect(
      await testTool.rejectionCodeOf(llm.chat({ ...HELLO, output: { schema: z.string() } })),
    ).toBe('leyyo.llm.invalid-request');
  });

  it('[3.12.2] structured output that does not fit the zod schema is LlmOutputError', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('{"city":"Paris","days":0}'));
    const error = await testTool.rejectionOf(llm.chat({ ...HELLO, output: { schema: Weather } }));
    expect(error).toBeInstanceOf(LlmOutputError);
    const causes = (error as LlmOutputError).$causes;
    expect(causes.some((c) => c instanceof ValidationError)).toBe(true);
  });

  it('[3.12.3] run validates the arguments; a misfit goes back as a failed result', async () => {
    const llm = await opened();
    const call = (id: string, input: Record<string, unknown>): LlmReply => ({
      model: 'fake-1',
      content: [{ type: 'tool-call', id, name: 'weather', input }],
      finish: 'tool-calls',
      usage: { inputTokens: 1, outputTokens: 1 },
    });
    llm.native.replies.push(call('c1', { city: 'Paris' }), call('c2', { city: 'Paris', days: 2 }));
    const seen: { city: string; days: number }[] = [];
    const tool: LlmToolHandler<z.output<typeof Weather>> = {
      name: 'weather',
      description: 'The weather',
      parameters: Weather,
      execute(input) {
        seen.push(input);
        return 'sunny';
      },
    };
    const result = await llm.run({ ...HELLO, tools: [tool] });
    expect(seen).toEqual([{ city: 'Paris', days: 2 }]);
    const failed = result.messages[2];
    expect(failed?.role).toBe('tool');
    expect(failed?.content[0]).toMatchObject({ id: 'c1', isError: true });
    expect(JSON.stringify(failed?.content)).toContain('$.days');
    expect(result.messages[4]?.content[0]).toMatchObject({ id: 'c2', output: 'sunny' });
  });
});

describe('[3.13] retries and prices', () => {
  it('[3.13.1] maxRetries is a whole number of at least 0, a price has input and output', () => {
    const make = (options: Record<string, unknown>): string | undefined =>
      testTool.codeOf(() => FakeLlm.create('checked').configure(options).attach());
    expect(make({ maxRetries: -1 })).toBe('leyyo.llm.invalid-options');
    expect(make({ maxRetries: 1.5 })).toBe('leyyo.llm.invalid-options');
    expect(make({ prices: { m: { input: 1 } } })).toBe('leyyo.llm.invalid-options');
    expect(make({ prices: { m: { input: 1, output: -2 } } })).toBe('leyyo.llm.invalid-options');
    expect(make({ prices: { m: { input: 1, output: 2, cachedInput: 'x' } } })).toBe(
      'leyyo.llm.invalid-options',
    );
    expect(make({ maxRetries: 0, prices: { m: { input: 1, output: 2 } } })).toBeUndefined();
  });

  it('[3.13.2] the usage of a priced model has its cost; run adds the costs up', async () => {
    const llm = FakeLlm.create('priced')
      .configure({
        model: 'fake-1',
        prices: {
          'fake-1': { input: 2, output: 10, cachedInput: 0.5, cacheWrite: 2.5 },
          'fake-2': { input: 1, output: 1 },
        },
      })
      .attach();
    await llm.connect();
    llm.native.replies.push({
      model: 'fake-1-2026',
      content: [{ type: 'text', text: 'a' }],
      finish: 'stop',
      usage: {
        inputTokens: 1_000_000,
        outputTokens: 100_000,
        cachedInputTokens: 400_000,
        cacheWriteTokens: 200_000,
      },
    });
    const usage = (await llm.chat(HELLO)).usage;
    // 400k fresh * 2 + 400k cached * 0.5 + 200k written * 2.5 + 100k out * 10, per million.
    expect(usage.cost).toBeCloseTo(0.8 + 0.2 + 0.5 + 1);
    expect(usage).toMatchObject({ cachedInputTokens: 400_000, cacheWriteTokens: 200_000 });
    llm.native.replies.push(textReply('b', 'fake-2'));
    expect((await llm.chat(HELLO)).usage.cost).toBeCloseTo(4 / 1_000_000);
    llm.native.replies.push(textReply('c', 'other'));
    expect((await llm.chat({ ...HELLO, model: 'other' })).usage.cost).toBeUndefined();
    llm.native.replies.push(textReply('d', 'fake-2'));
    const run = await llm.run({ ...HELLO, tools: [] });
    expect(run.usage).toEqual({ inputTokens: 3, outputTokens: 1, cost: 4 / 1_000_000 });
  });
});

describe('[3.14] audio', () => {
  it('[3.14.1] recordings go only to a driver that takes their type, by URL with hasAudioUrls', async () => {
    const plain = await opened('plain');
    const wav = { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' } as const;
    const ask = (llm: LlmBase, part: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({
          messages: [{ role: 'user', content: [{ type: 'text', text: 'Hear' }, part] }],
        } as LlmChatRequest),
      );
    expect(plain.audioTypes).toEqual([]);
    expect(plain.hasAudioUrls).toBe(false);
    expect(await ask(plain, wav)).toBe('leyyo.llm.not-supported');
    const able = FakeLlm.create('hearing')
      .configure({ model: 'fake-1', takes: { audioTypes: ['audio/wav', 'audio/mpeg'] } })
      .attach();
    await able.connect();
    expect(await ask(able, wav)).toBeUndefined();
    expect(able.native.prompts.at(-1)?.messages[0]?.content[1]).toEqual(wav);
    expect(await ask(able, { type: 'audio', mediaType: 'audio/flac', data: 'ZkxhQw==' })).toBe(
      'leyyo.llm.not-supported',
    );
    const linked = { type: 'audio', mediaType: 'audio/mpeg', url: 'https://x.io/a.mp3' };
    expect(await ask(able, linked)).toBe('leyyo.llm.not-supported');
    const any = FakeLlm.create('any-audio')
      .configure({ model: 'fake-1', takes: { audioTypes: ['audio/*'], audioUrls: true } })
      .attach();
    await any.connect();
    expect(await ask(any, linked)).toBeUndefined();
    expect(await ask(any, { type: 'audio', mediaType: 'audio/ogg', data: 'T2dnUw==' })).toBe(
      undefined,
    );
  });

  it('[3.14.2] audio parts are well formed and come only from the user', async () => {
    const llm = FakeLlm.create('formed-audio')
      .configure({ model: 'fake-1', takes: { audioTypes: ['audio/*'], audioUrls: true } })
      .attach();
    await llm.connect();
    const ask = (part: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({ messages: [{ role: 'user', content: [part] }] } as LlmChatRequest),
      );
    for (const part of [
      { type: 'audio', data: 'AAAA' },
      { type: 'audio', mediaType: 'video/mp4', data: 'AAAA' },
      { type: 'audio', mediaType: 'audio/wav' },
      { type: 'audio', mediaType: 'audio/wav', data: 'AAAA', url: 'https://x.io/a.wav' },
      { type: 'audio', mediaType: 'audio/wav', data: '' },
      { type: 'audio', mediaType: 'audio/wav', url: 'not a url' },
    ]) {
      expect(await ask(part)).toBe('leyyo.llm.invalid-request');
    }
    const audioOfModel = {
      messages: [
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'AAAA' }] },
      ],
    } as unknown as LlmChatRequest;
    expect(await testTool.rejectionCodeOf(llm.chat(audioOfModel))).toBe(
      'leyyo.llm.invalid-request',
    );
  });
});

describe('[3.15] refusals, tool arguments and leaks', () => {
  it('[3.15.1] a refusal of structured output is no output and no LlmOutputError', async () => {
    const llm = await opened();
    llm.native.replies.push({ ...textReply('I cannot help with that'), finish: 'content-filter' });
    const response = await llm.chat({ ...HELLO, output: { schema: { type: 'object' } } });
    expect(response.finish).toBe('content-filter');
    expect(response.text).toBe('I cannot help with that');
    expect(response.output).toBeUndefined();
  });

  it('[3.15.2] output that is not JSON keeps no parser error quoting the answer', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('My card is 4111 1111'));
    const error = await testTool.rejectionOf(
      llm.chat({ ...HELLO, output: { schema: { type: 'object' } } }),
    );
    expect(error).toBeInstanceOf(LlmOutputError);
    expect((error as LlmOutputError).params).toMatchObject({ reason: 'not-json' });
    expect((error as LlmOutputError).$causes).toEqual([]);
    expect(JSON.stringify((error as LlmOutputError).params)).not.toContain('4111');
  });

  it('[3.15.3] a zod type JSON Schema cannot hold is refused before the call', async () => {
    const llm = await opened();
    const calls = llm.native.calls.length;
    for (const schema of [z.object({ at: z.date() }), z.object({ n: z.bigint() })]) {
      expect(await testTool.rejectionCodeOf(llm.chat({ ...HELLO, output: { schema } }))).toBe(
        'leyyo.llm.invalid-request',
      );
      expect(
        await testTool.rejectionCodeOf(
          llm.run({ ...HELLO, tools: [{ name: 't', description: 'T', parameters: schema }] }),
        ),
      ).toBe('leyyo.llm.invalid-request');
    }
    expect(llm.native.calls.length).toBe(calls);
  });

  it('[3.15.4] tool arguments that are not a JSON object fail the answer; no tool runs', async () => {
    const llm = await opened();
    let runs = 0;
    const tools = [
      {
        name: 'add',
        description: 'Adds',
        execute: () => {
          runs++;
          return 'added';
        },
      },
    ];
    for (const args of ['{"n":', '[1]', '7', 'null', 3]) {
      llm.native.rawArgs = args;
      const error = await testTool.rejectionOf(llm.run({ ...HELLO, tools }));
      expect(error).toBeInstanceOf(LlmOutputError);
      expect((error as LlmOutputError).params).toMatchObject({
        reason: 'tool-arguments',
        tool: 'add',
      });
      expect(JSON.stringify((error as LlmOutputError).params)).not.toContain('"n"');
    }
    expect(runs).toBe(0);
    llm.native.rawArgs = '';
    llm.native.replies.push(textReply('done'));
    expect((await llm.run({ ...HELLO, tools })).response.text).toBe('done');
    expect(runs).toBe(1);
  });

  it("[3.15.5] a tool's error message never reaches the provider; it is logged", async () => {
    const llm = await opened();
    const error = vi.fn();
    vi.spyOn(logger, 'named').mockReturnValue({ error } as unknown as ReturnType<
      typeof logger.named
    >);
    const thrown = fakeLibraryError('other', 'row of user 42: alice@x.io');
    llm.native.replies.push(
      {
        model: 'fake-1',
        content: [{ type: 'tool-call', id: 'c0', name: 'find', input: {} }],
        finish: 'tool-calls',
        usage: { inputTokens: 1, outputTokens: 1 },
      },
      textReply('done'),
    );
    const result = await llm.run({
      ...HELLO,
      tools: [
        {
          name: 'find',
          description: 'Finds',
          execute: () => {
            throw thrown;
          },
        },
      ],
    });
    expect(result.messages[2]?.content).toEqual([
      { type: 'tool-result', id: 'c0', name: 'find', output: 'The tool failed.', isError: true },
    ]);
    expect(JSON.stringify(llm.native.prompts.at(-1)?.messages)).not.toContain('alice');
    expect(error).toHaveBeenCalledWith('A tool of the model failed', thrown, {
      llm: 'main',
      tool: 'find',
      call: 'c0',
    });
  });

  it('[3.15.6] a quota error carries retryAfterMs from retry-after-ms or Retry-After', () => {
    const llm = FakeLlm.create().configure({}).attach();
    const quota = (headers: unknown): unknown =>
      llm.mapError(Object.assign(fakeLibraryError('quota'), { headers }));
    const paramsOf = (e: unknown): Record<string, unknown> => (e as LlmQuotaError).params;
    expect(paramsOf(quota(new Headers({ 'retry-after-ms': '1500' })))).toMatchObject({
      retryAfterMs: 1500,
    });
    expect(paramsOf(quota(new Headers({ 'retry-after': '2' })))).toMatchObject({
      retryAfterMs: 2000,
    });
    expect(paramsOf(quota({ 'retry-after': '3' }))).toMatchObject({ retryAfterMs: 3000 });
    const date = paramsOf(quota({ 'retry-after': new Date(Date.now() + 60_000).toUTCString() }));
    expect(date['retryAfterMs']).toBeGreaterThan(50_000);
    expect(paramsOf(quota(new Headers()))).not.toHaveProperty('retryAfterMs');
    expect(paramsOf(quota({ 'retry-after': 'soon' }))).not.toHaveProperty('retryAfterMs');
  });

  it('[3.15.7] toolCallOf keeps a signature and takes an object or no arguments', () => {
    const llm = FakeLlm.create().configure({}).attach();
    expect(llm.callOf('c1', 'f', { a: 1 }, 'sig')).toEqual({
      type: 'tool-call',
      id: 'c1',
      name: 'f',
      input: { a: 1 },
      signature: 'sig',
    });
    expect(llm.callOf('c2', 'f', undefined)).toEqual({
      type: 'tool-call',
      id: 'c2',
      name: 'f',
      input: {},
    });
  });
});

describe('[3.16] timeouts and abandoned streams', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  /** Never settles; the fake provider stalls after its headers. */
  const stall = (): Promise<void> => new Promise(() => undefined);

  it('[3.16.1] by default a chat stops after 10 minutes, a ping after 15 s, a stream after 2 idle minutes', async () => {
    vi.useFakeTimers();
    const llm = await opened('stalled');
    llm.native.hold = stall;
    const chat = testTool.rejectionOf(llm.chat(HELLO));
    await vi.advanceTimersByTimeAsync(LLM_DEFAULT_TIMEOUT_MS);
    const chatError = await chat;
    expect(chatError).toBeInstanceOf(LlmTimeoutError);
    expect((chatError as LlmTimeoutError).params).toMatchObject({ op: 'chat', timeoutMs: 600_000 });
    expect(llm.native.prompts.at(-1)?.timeoutMs).toBe(600_000);
    expect(llm.native.prompts.at(-1)?.signal.aborted).toBe(true);
    const ping = testTool.rejectionOf(llm.ping());
    await vi.advanceTimersByTimeAsync(LLM_DEFAULT_PING_TIMEOUT_MS);
    const pingError = await ping;
    expect(pingError).toBeInstanceOf(LlmTimeoutError);
    expect((pingError as LlmTimeoutError).params).toMatchObject({ op: 'ping', timeoutMs: 15_000 });
    expect(llm.native.checks.at(-1)).toMatchObject({ timeoutMs: 15_000 });
    expect(llm.native.checks.at(-1)?.signal.aborted).toBe(true);
    const stream = testTool.rejectionOf(chunksOf(llm.stream(HELLO)));
    await vi.advanceTimersByTimeAsync(LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS);
    const streamError = await stream;
    expect(streamError).toBeInstanceOf(LlmTimeoutError);
    expect((streamError as LlmTimeoutError).params).toMatchObject({
      op: 'stream',
      timeoutMs: 120_000,
    });
    expect(llm.native.prompts.at(-1)?.timeoutMs).toBe(120_000);
  });

  it('[3.16.2] 0 turns a timeout off; a timeout is a whole number of at least 0', async () => {
    vi.useFakeTimers();
    const llm = FakeLlm.create('patient')
      .configure({ model: 'fake-1', timeoutMs: 0, streamIdleTimeoutMs: 0, pingTimeoutMs: 0 })
      .attach();
    await llm.connect();
    llm.native.hold = stall;
    const controller = new AbortController();
    const chat = testTool.rejectionOf(llm.chat({ ...HELLO, signal: controller.signal }));
    const ping = llm.ping().then(
      () => 'done',
      () => 'failed',
    );
    let settled = false;
    void ping.then(() => {
      settled = true;
    });
    await vi.advanceTimersByTimeAsync(24 * 60 * 60 * 1000);
    expect(settled).toBe(false);
    expect(llm.native.prompts.at(-1)).not.toHaveProperty('timeoutMs');
    expect(llm.native.checks.at(-1)).not.toHaveProperty('timeoutMs');
    controller.abort();
    expect(await chat).toBeInstanceOf(LlmCancelledError);
    for (const key of ['timeoutMs', 'streamIdleTimeoutMs', 'pingTimeoutMs'] as const) {
      expect(
        testTool.codeOf(() =>
          FakeLlm.create(`negative-${String(key.length)}`)
            .configure({ [key]: -1 })
            .attach(),
        ),
      ).toBe('leyyo.llm.invalid-options');
      expect(
        testTool.codeOf(() =>
          FakeLlm.create(`fraction-${String(key.length)}`)
            .configure({ [key]: 2.5 })
            .attach(),
        ),
      ).toBe('leyyo.llm.invalid-options');
    }
  });

  it('[3.16.3] the time the caller takes with a chunk never counts toward the idle timeout', async () => {
    vi.useFakeTimers();
    const llm = FakeLlm.create('slow-reader')
      .configure({ model: 'fake-1', streamIdleTimeoutMs: 30_000 })
      .attach();
    await llm.connect();
    llm.native.hold = () =>
      new Promise((resolve) => {
        setTimeout(resolve, 1000);
      });
    llm.native.deltas = [
      { type: 'text', text: 'a' },
      { type: 'text', text: 'b' },
      { type: 'reply', reply: textReply('ab') },
    ];
    // A consumer that writes each chunk to a slow client: 31 s per chunk.
    const read = (async (): Promise<LlmChunk[]> => {
      const chunks: LlmChunk[] = [];
      for await (const chunk of llm.stream(HELLO)) {
        chunks.push(chunk);
        await new Promise((resolve) => {
          setTimeout(resolve, 31_000);
        });
      }
      return chunks;
    })();
    const outcome = read.then(
      (chunks) => chunks,
      (e: unknown) => e,
    );
    await vi.advanceTimersByTimeAsync(200_000);
    const chunks = await outcome;
    expect(chunks).toHaveLength(3);
    expect(llm.native.prompts.at(-1)?.signal.aborted).toBe(false);
  });

  it('[3.16.4] an error the caller throws into a stream comes back as it is, never mapped or counted', async () => {
    const llm = await opened('thrower');
    const mapError = vi.spyOn(llm, 'mapError');
    const measured = vi.spyOn(llmMetrics, 'measured');
    const stream = llm.stream(HELLO);
    expect((await stream.next()).value).toEqual({ type: 'text', text: 'ok' });
    const own = new Error('the client went away');
    expect(await testTool.rejectionOf(stream.throw(own))).toBe(own);
    expect(mapError).not.toHaveBeenCalled();
    expect(measured).not.toHaveBeenCalledWith('thrower', 'stream', 'error', expect.any(Number));
    expect(llm.native.prompts.at(-1)?.signal.aborted).toBe(true);
  });

  it('[3.16.5] a caller that stops reading cancels the request; a finished stream does not', async () => {
    const llm = await opened('quitter');
    llm.native.deltas = [
      { type: 'text', text: 'a' },
      { type: 'text', text: 'b' },
      { type: 'reply', reply: textReply('ab') },
    ];
    for await (const chunk of llm.stream(HELLO)) {
      expect(chunk).toEqual({ type: 'text', text: 'a' });
      break;
    }
    expect(llm.native.prompts.at(-1)?.signal.aborted).toBe(true);
    expect(await chunksOf(llm.stream(HELLO))).toHaveLength(3);
    expect(llm.native.prompts.at(-1)?.signal.aborted).toBe(false);
  });
});
