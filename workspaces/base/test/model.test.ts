import { afterEach, describe, expect, it } from 'vitest';
import { DeveloperError, Injectable } from '@leyyo/core';
import {
  InjectLlm,
  LlmCancelledError,
  LlmHost,
  LlmOutputError,
  LlmProviderError,
  LlmQuotaError,
  LlmRequestError,
  LlmStepLimitError,
  LlmUnavailableError,
  llms,
  type LlmChatRequest,
  type LlmChunk,
  type LlmBase,
} from '@leyyo/llm';
import { FakeLibraryError, FakeLlm, OtherLlm, textReply } from './fake.ts';

/** A config token; the fake driver has no config. */
const FAKE_CONFIG = 'leyyo.llm.fake.FakeConfig';

/** The key of a developer error, or `undefined` for anything else. */
function codeOf(call: () => unknown): string | undefined {
  try {
    call();
  } catch (e) {
    return e instanceof DeveloperError ? e.code : undefined;
  }
  return undefined;
}

/** The error a promise rejects with, or `undefined`. */
async function errorOf(promise: Promise<unknown>): Promise<unknown> {
  return promise.then(
    () => undefined,
    (e: unknown) => e,
  );
}

/** The key of the developer error a promise rejects with. */
async function keyOf(promise: Promise<unknown>): Promise<string | undefined> {
  const error = await errorOf(promise);
  return error instanceof DeveloperError ? error.code : undefined;
}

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
});

describe('[3.1] pool', () => {
  it('[3.1.1] finds an attached model by its name, `main` without one', () => {
    const main = FakeLlm.create().configure({}).attach();
    const chat = FakeLlm.create('chat').configure({}).attach();
    expect(main.name).toBe('main');
    expect(llms.get('main')).toBe(main);
    expect(llms.get()).toBe(main);
    expect(llms.get('chat')).toBe(chat);
    expect(llms.find('other')).toBeUndefined();
    expect(llms.list()).toEqual([main, chat]);
  });

  it('[3.1.2] get throws for a missing name', () => {
    expect(codeOf(() => llms.get('other'))).toBe('leyyo.llm.not-found');
  });

  it('[3.1.3] gets a model typed by its class, and checks the class', () => {
    const main = FakeLlm.create('main').configure({}).attach();
    expect(llms.get(FakeLlm, 'main')).toBe(main);
    expect(codeOf(() => llms.get(OtherLlm, 'main'))).toBe('leyyo.llm.wrong-class');
  });

  it('[3.1.4] refuses a second model of the same name', () => {
    FakeLlm.create('main').configure({}).attach();
    expect(codeOf(() => FakeLlm.create('main').configure({}).attach())).toBe(
      'leyyo.llm.duplicate-name',
    );
  });
});

describe('[3.2] setup', () => {
  it('[3.2.1] a setup is attached once', () => {
    const setup = FakeLlm.create('a').configure({});
    setup.attach();
    expect(codeOf(() => setup.attach())).toBe('leyyo.llm.attached');
  });

  it('[3.2.2] each method is called once', () => {
    expect(codeOf(() => FakeLlm.create('a').configure({}).configure({}))).toBe(
      'leyyo.llm.repeated-option',
    );
    expect(codeOf(() => FakeLlm.create('b').native({}).native({}))).toBe(
      'leyyo.llm.repeated-option',
    );
  });

  it('[3.2.3] .configure() is required; .native() gives the library options under the options', () => {
    expect(codeOf(() => FakeLlm.create('a').native({}).attach())).toBe('leyyo.llm.missing-options');
    expect(codeOf(() => FakeLlm.create('b').configure(FAKE_CONFIG).attach())).toBe(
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

  it('[3.2.4] a name is kebab-case; maxTokens and timeoutMs are positive integers', () => {
    expect(codeOf(() => FakeLlm.create('Main').configure({}).attach())).toBe(
      'leyyo.llm.invalid-name',
    );
    expect(codeOf(() => FakeLlm.create('a').configure({ maxTokens: 0 }).attach())).toBe(
      'leyyo.llm.invalid-options',
    );
    expect(codeOf(() => FakeLlm.create('b').configure({ timeoutMs: 1.5 }).attach())).toBe(
      'leyyo.llm.invalid-options',
    );
  });
});

describe('[3.3] host', () => {
  it('[3.3.1] opens every model at bootstrap and closes them at shutdown', async () => {
    const one = FakeLlm.create('one').configure({}).attach();
    const two = FakeLlm.create('two').configure({}).attach();
    const host = new LlmHost();
    await host.connect();
    expect([one.isConnected, two.isConnected]).toEqual([true, true]);
    const native = one.native;
    await one.connect();
    expect(one.native).toBe(native);
    await host.close();
    expect([one.isConnected, two.isConnected]).toEqual([false, false]);
    expect(native.isClosed).toBe(true);
    await one.close();
  });

  it('[3.3.2] a setup left without attach() and its options stops the bootstrap', async () => {
    FakeLlm.create('lost');
    await expect(new LlmHost().connect()).rejects.toThrow(DeveloperError);
  });

  it('[3.3.3] a model that cannot open stops the bootstrap with a mapped error', async () => {
    const llm = FakeLlm.create('broken').configure({}).attach();
    llm.failOpen = new FakeLibraryError('other', 'refused');
    const error = await errorOf(new LlmHost().connect());
    expect(error).toBeInstanceOf(LlmProviderError);
    expect((error as LlmProviderError).params).toMatchObject({ llm: 'broken', op: 'connect' });
  });
});

describe('[3.4] calls and errors', () => {
  it('[3.4.1] runs nothing before connect', async () => {
    const llm = FakeLlm.create().configure({ model: 'm' }).attach();
    await expect(llm.chat(HELLO)).rejects.toThrow(LlmUnavailableError);
    await expect(chunksOf(llm.stream(HELLO))).rejects.toThrow(LlmUnavailableError);
    expect(codeOf(() => llm.native)).toBe('leyyo.llm.not-open');
  });

  it('[3.4.2] maps the errors of the library, the original as the cause', async () => {
    const llm = await opened();
    const original = new FakeLibraryError('quota', 'too many requests');
    llm.native.next = original;
    const error = await errorOf(llm.chat(HELLO));
    expect(error).toBeInstanceOf(LlmQuotaError);
    expect((error as LlmQuotaError).params).toMatchObject({ llm: 'main', op: 'chat' });
    expect((error as LlmQuotaError).$causes).toContain(original);
  });

  it('[3.4.3] an unknown error is LlmProviderError; an error of the platform stays', () => {
    const llm = FakeLlm.create().configure({}).attach();
    expect(llm.mapError(new FakeLibraryError('other'))).toBeInstanceOf(LlmProviderError);
    const own = new LlmRequestError({ llm: 'x', op: 'y' });
    expect(llm.mapError(own)).toBe(own);
    const developer = new DeveloperError('x.y', 'z');
    expect(llm.mapError(developer)).toBe(developer);
  });

  it('[3.4.4] a call longer than timeoutMs is LlmUnavailableError, and its signal aborts', async () => {
    const llm = await opened('slow', 20);
    let seen: AbortSignal | undefined;
    llm.native.hold = (signal) => {
      seen = signal;
      return new Promise(() => undefined);
    };
    const error = await errorOf(llm.chat(HELLO));
    expect(error).toBeInstanceOf(LlmUnavailableError);
    expect((error as LlmUnavailableError).params).toMatchObject({ op: 'chat', timeoutMs: 20 });
    expect(seen?.aborted).toBe(true);
    llm.native.hold = undefined;
    expect((await llm.chat(HELLO)).text).toBe('ok');
  });

  it("[3.4.5] the caller's signal cancels a call", async () => {
    const llm = await opened();
    const controller = new AbortController();
    llm.native.hold = () => new Promise(() => undefined);
    const pending = errorOf(llm.chat({ ...HELLO, signal: controller.signal }));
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
    const error = await errorOf(llm.chat({ ...HELLO, output: { schema: { type: 'object' } } }));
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

  it('[3.5.6] a stream waits timeoutMs for each chunk; errors are mapped', async () => {
    const llm = await opened('slow', 20);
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
    await expect(chunksOf(llm.stream(HELLO))).rejects.toThrow(LlmUnavailableError);
    llm.native.hold = undefined;
    llm.native.deltas = undefined;
    llm.native.next = new FakeLibraryError('quota');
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
            throw new FakeLibraryError('other', 'broken');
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
      { type: 'tool-result', id: 'c1', name: 'fail', output: 'broken', isError: true },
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
    const error = await errorOf(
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
    expect(await keyOf(llm.run({ ...HELLO, tools: [], maxSteps: 0 }))).toBe(
      'leyyo.llm.invalid-request',
    );
    const broken = { name: 'a', description: 'A', execute: 'no' } as never;
    expect(await keyOf(llm.run({ ...HELLO, tools: [broken] }))).toBe('leyyo.llm.invalid-request');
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
    expect(await keyOf(llm.embed({ inputs: [] }))).toBe('leyyo.llm.invalid-request');
    expect(await keyOf(llm.embed({ inputs: [''] }))).toBe('leyyo.llm.invalid-request');
    expect(await keyOf(llm.embed({ inputs: ['a'], dimensions: 0 }))).toBe(
      'leyyo.llm.invalid-request',
    );
    const unnamed = FakeLlm.create('none').configure({}).attach();
    expect(await keyOf(unnamed.embed({ inputs: ['a'] }))).toBe('leyyo.llm.no-model');
    const without = FakeLlm.create('without').configure({ hasEmbeddings: false }).attach();
    expect(await keyOf(without.embed({ model: 'x', inputs: ['a'] }))).toBe(
      'leyyo.llm.no-embeddings',
    );
  });
});

describe('[3.8] checks of the request', () => {
  it('[3.8.1] a chat needs a model and messages starting from the user', async () => {
    const unnamed = FakeLlm.create('none').configure({}).attach();
    expect(await keyOf(unnamed.chat(HELLO))).toBe('leyyo.llm.no-model');
    const llm = await opened();
    const invalid = (request: unknown): Promise<string | undefined> =>
      keyOf(llm.chat(request as LlmChatRequest));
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
      keyOf(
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
      keyOf(llm.chat({ ...HELLO, ...extra }));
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
    expect(codeOf(() => service.wrong)).toBe('leyyo.llm.wrong-class');
  });
});
