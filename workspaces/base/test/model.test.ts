import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { DeveloperError, Injectable, logger, ValidationError, Logger } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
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
import { LlmMemory } from '@leyyo/llm/testing';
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

describe('pool', () => {
  test('[llm-t100] gets a model typed by its class, and checks the class', () => {
    const main = FakeLlm.create('main').configure({}).attach();
    assert.equal(llms.get(FakeLlm, 'main'), main);
    assert.equal(
      testTool.codeOf(() => llms.get(OtherLlm, 'main')),
      'leyyo.llm.wrong-class',
    );
  });
});

describe('setup', () => {
  test('[llm-t101] each method is called once', () => {
    assert.equal(
      testTool.codeOf(() => FakeLlm.create('a').configure({}).configure({})),
      'leyyo.core.setup.repeated-option',
    );
    assert.equal(
      testTool.codeOf(() => FakeLlm.create('b').native({}).native({})),
      'leyyo.core.setup.repeated-option',
    );
  });

  test('[llm-t276] the errors of a setup name the class of its own driver in their fix', () => {
    const fixOf = (work: () => unknown): string =>
      String((testTool.errorOf(work) as DeveloperError).params['fix']);
    assert.match(
      fixOf(() => FakeLlm.create('a').configure({}).configure({})),
      /FakeLlm\.named\(/,
    );
    assert.match(
      fixOf(() => LlmMemory.create('b').configure({}).configure({})),
      /LlmMemory\.named\(/,
    );
    const attached = LlmMemory.create('c').configure({ model: 'memory' });
    attached.attach();
    assert.match(
      fixOf(() => attached.configure({ model: 'other' })),
      /LlmMemory\.named\(/,
    );
    assert.match(
      fixOf(() => FakeLlm.create('d').attach()),
      /FakeLlm\.named\('d'\)/,
    );
    assert.equal(fixOf(() => FakeLlm.create('e').attach()).includes('LlmOpenai'), false);
  });

  test('[llm-t102] .configure() is required; .native() gives the library options under the options', () => {
    assert.equal(
      testTool.codeOf(() => FakeLlm.create('a').native({}).attach()),
      'leyyo.llm.missing-options',
    );
    assert.equal(
      testTool.codeOf(() => FakeLlm.create('b').configure(FAKE_CONFIG).attach()),
      'leyyo.core.config.no-config',
    );
    const llm = FakeLlm.create('c')
      .native({ label: 'mine', model: 'native' })
      .configure({ model: 'm', embeddingModel: 'e' })
      .attach();
    testMatch.same(llm.$leyyo.options(), { model: 'm', embeddingModel: 'e' });
    testMatch.same(llm.$leyyo.library, { label: 'mine', model: 'native' });
    testMatch.same([llm.model, llm.embeddingModel], ['m', 'e']);
    testMatch.same(llm.libraryOptions(), { label: 'mine', model: 'm' });
    const plain = FakeLlm.create('d').configure({}).attach();
    testMatch.same(plain.libraryOptions(), { label: 'default' });
  });

  test('[llm-t103] maxTokens and timeoutMs are positive integers', () => {
    assert.equal(
      testTool.codeOf(() => FakeLlm.create('a').configure({ maxTokens: 0 }).attach()),
      'leyyo.llm.invalid-options',
    );
    assert.equal(
      testTool.codeOf(() => FakeLlm.create('b').configure({ timeoutMs: 1.5 }).attach()),
      'leyyo.llm.invalid-options',
    );
  });
});

describe('host', () => {
  test('[llm-t104] a model that cannot open stops the bootstrap with a mapped error', async () => {
    // Eager: a connection left for its first call opens there (llm-t278).
    const llm = FakeLlm.create('broken').configure({ eager: true }).attach();
    llm.failOpen = fakeLibraryError('other', 'refused');
    const error = await testTool.rejectionOf(new LlmHost().connect());
    assert.ok(error instanceof LlmProviderError);
    testMatch.like(error.params, { llm: 'broken', op: 'connect' });
  });
});

describe('calls and errors', () => {
  test('[llm-t105] runs nothing before connect', async () => {
    const llm = FakeLlm.create().configure({ model: 'm' }).attach();
    await assert.rejects(llm.chat(HELLO), LlmUnavailableError);
    await assert.rejects(chunksOf(llm.stream(HELLO)), LlmUnavailableError);
    assert.equal(
      testTool.codeOf(() => llm.native),
      'leyyo.llm.not-open',
    );
  });

  test('[llm-t106] maps the errors of the library, the original as the cause', async () => {
    const llm = await opened();
    const original = fakeLibraryError('quota', 'too many requests');
    llm.native.next = original;
    const error = await testTool.rejectionOf(llm.chat(HELLO));
    assert.ok(error instanceof LlmQuotaError);
    testMatch.like(error.params, { llm: 'main', op: 'chat' });
    assert.ok(error.$causes.includes(original));
  });

  test('[llm-t107] an unknown error is LlmProviderError; an error of the platform stays', () => {
    const llm = FakeLlm.create().configure({}).attach();
    assert.ok(llm.mapError(fakeLibraryError('other')) instanceof LlmProviderError);
    const own = new LlmRequestError({ llm: 'x', op: 'y' });
    assert.equal(llm.mapError(own), own);
    const developer = new DeveloperError('x.y', 'z');
    assert.equal(llm.mapError(developer), developer);
  });

  test('[llm-t108] a call longer than timeoutMs is LlmTimeoutError, and its signal aborts', async () => {
    const llm = await opened('slow', 20);
    let seen: AbortSignal | undefined;
    llm.native.hold = (signal) => {
      seen = signal;
      return new Promise(() => undefined);
    };
    const error = await testTool.rejectionOf(llm.chat(HELLO));
    assert.ok(error instanceof LlmTimeoutError);
    testMatch.like(error.params, { op: 'chat', timeoutMs: 20 });
    assert.equal(seen?.aborted, true);
    llm.native.hold = undefined;
    assert.equal((await llm.chat(HELLO)).text, 'ok');
  });

  test("[llm-t109] the caller's signal cancels a call", async () => {
    const llm = await opened();
    const controller = new AbortController();
    llm.native.hold = () => new Promise(() => undefined);
    const pending = testTool.rejectionOf(llm.chat({ ...HELLO, signal: controller.signal }));
    controller.abort();
    assert.ok((await pending) instanceof LlmCancelledError);
    const aborted = AbortSignal.abort();
    llm.native.hold = undefined;
    await assert.rejects(llm.chat({ ...HELLO, signal: aborted }), LlmCancelledError);
  });

  test('[llm-t110] the driver gets the defaults, the content as parts, the tool choice', async () => {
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
    testMatch.like(first, {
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
    testMatch.like(second, {
      model: 'fake-2',
      maxTokens: 10,
      toolChoice: 'auto',
      output: { name: 'output', schema: { type: 'object' } },
    });
  });
});

describe('answers', () => {
  test('[llm-t111] the answer joins its text and lists its tool calls', async () => {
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
    assert.equal(response.text, 'Let me look.');
    testMatch.same(response.toolCalls, [{ id: 'c1', name: 'find', input: { q: 'x' } }]);
    assert.equal(response.message.role, 'assistant');
    assert.equal(response.output, undefined);
  });

  test('[llm-t383] a fenced answer is unwrapped in any form; one full of whitespace costs no time', async () => {
    const llm = await opened();
    const output = { schema: { type: 'object' } } as const;
    const ask = async (text: string): Promise<unknown> => {
      llm.native.replies.push(textReply(text));
      return (await llm.chat({ ...HELLO, output })).output;
    };
    for (const text of [
      '```json\n{"b":2}\n```',
      ' \n```\n{"b":2}```\n\n',
      '```json{"b":2}```',
      '\n{"b":2}\n',
    ]) {
      testMatch.same(await ask(text), { b: 2 });
    }
    testMatch.same(await ask('```json\n{"md":"```ts\\ncode\\n```"}\n```'), {
      md: '```ts\ncode\n```',
    });
    const started = performance.now();
    for (const text of [
      `\`\`\`json${'\n'.repeat(3000)}x`,
      `\`\`\`json\n{"a":"${' '.repeat(100_000)}`,
      `\`\`\`${' '.repeat(100_000)}x\`\`\``,
    ]) {
      const failed = await testTool.rejectionOf(ask(text));
      assert.ok(failed instanceof LlmOutputError, String(failed));
    }
    assert.ok(performance.now() - started < 1000, String(performance.now() - started));
  });

  test('[llm-t112] structured output is parsed, also inside a code fence', async () => {
    const llm = await opened();
    const output = { schema: { type: 'object' } } as const;
    llm.native.replies.push(textReply('{"a":1}'), textReply('```json\n{"b":2}\n```'));
    testMatch.same((await llm.chat({ ...HELLO, output })).output, { a: 1 });
    testMatch.same((await llm.chat({ ...HELLO, output })).output, { b: 2 });
  });

  test('[llm-t113] structured output that is not JSON is LlmOutputError', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('Sure! Here it is'));
    const error = await testTool.rejectionOf(
      llm.chat({ ...HELLO, output: { schema: { type: 'object' } } }),
    );
    assert.ok(error instanceof LlmOutputError);
    testMatch.like(error.params, { model: 'fake-1', finish: 'stop' });
  });

  test('[llm-t114] a stream gives the text chunks and the whole answer', async () => {
    const llm = await opened();
    llm.native.deltas = [
      { type: 'text', text: 'Hel' },
      { type: 'text', text: '' },
      { type: 'text', text: 'lo' },
      { type: 'reply', reply: textReply('Hello') },
    ];
    const chunks = await chunksOf(llm.stream(HELLO));
    testMatch.same(chunks.slice(0, 2), [
      { type: 'text', text: 'Hel' },
      { type: 'text', text: 'lo' },
    ]);
    testMatch.like(chunks[2], { type: 'done', response: { text: 'Hello' } });
  });

  test('[llm-t115] a stream without a whole answer is LlmProviderError', async () => {
    const llm = await opened();
    llm.native.deltas = [{ type: 'text', text: 'Hel' }];
    await assert.rejects(chunksOf(llm.stream(HELLO)), LlmProviderError);
  });

  test('[llm-t116] a stream waits streamIdleTimeoutMs for each chunk; errors are mapped', async () => {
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
    assert.equal((await chunksOf(llm.stream(HELLO))).length, 4);
    llm.native.hold = () => new Promise(() => undefined);
    await assert.rejects(chunksOf(llm.stream(HELLO)), LlmTimeoutError);
    llm.native.hold = undefined;
    llm.native.deltas = undefined;
    llm.native.next = fakeLibraryError('quota');
    await assert.rejects(chunksOf(llm.stream(HELLO)), LlmQuotaError);
    const controller = new AbortController();
    controller.abort();
    await assert.rejects(
      chunksOf(llm.stream({ ...HELLO, signal: controller.signal })),
      LlmCancelledError,
    );
  });
});

describe('tool loop', () => {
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

  test('[llm-t117] runs the tools until the model answers, results going back', async () => {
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
    assert.equal(result.response.text, 'done');
    assert.equal(result.steps.length, 2);
    testMatch.same(result.usage, { inputTokens: 4, outputTokens: 2 });
    testMatch.same(
      result.messages.map((m) => m.role),
      ['user', 'assistant', 'tool', 'assistant'],
    );
    testMatch.same(result.messages[2]?.content, [
      { type: 'tool-result', id: 'c0', name: 'add', output: 'added 0' },
      { type: 'tool-result', id: 'c1', name: 'fail', output: 'The tool failed.', isError: true },
      { type: 'tool-result', id: 'c2', name: 'json', output: '{"ok":true}' },
    ]);
    testMatch.same(
      llm.native.prompts.map((p) => p.toolChoice),
      ['required', 'auto'],
    );
    testMatch.same(llm.native.prompts[0]?.tools[0], { name: 'add', description: 'Adds' });
  });

  test('[llm-t118] a call of a tool without code ends the loop', async () => {
    const llm = await opened();
    llm.native.replies.push(calling('ask'));
    const result = await llm.run({
      ...HELLO,
      tools: [{ name: 'ask', description: 'Asks the user' }],
    });
    assert.equal(result.steps.length, 1);
    assert.equal(result.response.toolCalls[0]?.name, 'ask');
  });

  test('[llm-t119] the loop stops at maxSteps', async () => {
    const llm = await opened();
    llm.native.replies.push(calling('add'), calling('add'));
    const error = await testTool.rejectionOf(
      llm.run({
        ...HELLO,
        maxSteps: 2,
        tools: [{ name: 'add', description: 'Adds', execute: () => undefined }],
      }),
    );
    assert.ok(error instanceof LlmStepLimitError);
    testMatch.like(error.params, { maxSteps: 2 });
  });

  test('[llm-t120] maxSteps is 1 to 100 and execute a function', async () => {
    const llm = await opened();
    assert.equal(
      await testTool.rejectionCodeOf(llm.run({ ...HELLO, tools: [], maxSteps: 0 })),
      'leyyo.llm.invalid-request',
    );
    const broken = { name: 'a', description: 'A', execute: 'no' } as never;
    assert.equal(
      await testTool.rejectionCodeOf(llm.run({ ...HELLO, tools: [broken] })),
      'leyyo.llm.invalid-request',
    );
  });
});

describe('embeddings', () => {
  test('[llm-t121] gives the vectors of the default embedding model', async () => {
    const llm = FakeLlm.create().configure({ embeddingModel: 'emb' }).attach();
    await llm.connect();
    llm.native.vectors = [
      [1, 2],
      [3, 4],
    ];
    const response = await llm.embed({ inputs: ['a', 'b'], dimensions: 2 });
    testMatch.same(response, {
      model: 'emb',
      vectors: [
        [1, 2],
        [3, 4],
      ],
      inputTokens: 2,
    });
    testMatch.same(llm.native.calls, ['embed emb']);
  });

  test('[llm-t122] a wrong number of vectors is LlmProviderError', async () => {
    const llm = FakeLlm.create().configure({ embeddingModel: 'emb' }).attach();
    await llm.connect();
    llm.native.vectors = [[1]];
    await assert.rejects(llm.embed({ inputs: ['a', 'b'] }), LlmProviderError);
  });

  test('[llm-t123] checks the request and whether the provider makes embeddings', async () => {
    const llm = FakeLlm.create().configure({ embeddingModel: 'emb' }).attach();
    await llm.connect();
    assert.equal(
      await testTool.rejectionCodeOf(llm.embed({ inputs: [] })),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await testTool.rejectionCodeOf(llm.embed({ inputs: [''] })),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await testTool.rejectionCodeOf(llm.embed({ inputs: ['a'], dimensions: 0 })),
      'leyyo.llm.invalid-request',
    );
    const unnamed = FakeLlm.create('none').configure({}).attach();
    assert.equal(
      await testTool.rejectionCodeOf(unnamed.embed({ inputs: ['a'] })),
      'leyyo.llm.no-model',
    );
    const without = FakeLlm.create('without').configure({ hasEmbeddings: false }).attach();
    assert.equal(
      await testTool.rejectionCodeOf(without.embed({ model: 'x', inputs: ['a'] })),
      'leyyo.llm.no-embeddings',
    );
  });
});

describe('checks of the request', () => {
  test('[llm-t124] a chat needs a model and messages starting from the user', async () => {
    const unnamed = FakeLlm.create('none').configure({}).attach();
    assert.equal(await testTool.rejectionCodeOf(unnamed.chat(HELLO)), 'leyyo.llm.no-model');
    const llm = await opened();
    const invalid = (request: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(llm.chat(request as LlmChatRequest));
    assert.equal(await invalid({ messages: [] }), 'leyyo.llm.invalid-request');
    assert.equal(
      await invalid({ messages: [{ role: 'assistant', content: 'Hi' }] }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid({ messages: [{ role: 'system', content: 'Hi' }] }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid({ messages: [{ role: 'user', content: [] }] }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(await invalid({ ...HELLO, system: 1 }), 'leyyo.llm.invalid-request');
  });

  test('[llm-t125] every part is of its role and well formed', async () => {
    const llm = await opened();
    const invalid = (content: unknown, role = 'user'): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({
          messages: [{ role: 'user', content: 'Hi' }, { role, content } as never],
        }),
      );
    assert.equal(
      await invalid([{ type: 'tool-call', id: 'a', name: 'b', input: {} }]),
      'leyyo.llm.invalid-request',
    );
    assert.equal(await invalid([{ type: 'text' }]), 'leyyo.llm.invalid-request');
    assert.equal(
      await invalid([{ type: 'image', mediaType: 'text/plain', data: 'x' }]),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid([{ type: 'tool-call', id: 'a', name: 'b' }], 'assistant'),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid([{ type: 'tool-result', id: 'a', name: 'b' }], 'tool'),
      'leyyo.llm.invalid-request',
    );
    assert.equal(await invalid([null]), 'leyyo.llm.invalid-request');
    assert.equal(
      await invalid([{ type: 'image', mediaType: 'image/png', data: 'iVBORw0KGgo=' }]),
      undefined,
    );
  });

  test('[llm-t126] tools, the tool choice and the sampling options are checked', async () => {
    const llm = await opened();
    const invalid = (extra: Record<string, unknown>): Promise<string | undefined> =>
      testTool.rejectionCodeOf(llm.chat({ ...HELLO, ...extra }));
    const tool = { name: 'a', description: 'A' };
    assert.equal(
      await invalid({ tools: [{ name: 'a b', description: 'A' }] }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid({ tools: [{ name: 'a', description: '' }] }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid({ tools: [{ ...tool, parameters: { type: 'string' } }] }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(await invalid({ tools: [tool, tool] }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ toolChoice: 'always' }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ toolChoice: 'required' }), 'leyyo.llm.invalid-request');
    assert.equal(
      await invalid({ tools: [tool], toolChoice: { name: 'b' } }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(await invalid({ maxTokens: 0 }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ temperature: 3 }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ topP: 0 }), 'leyyo.llm.invalid-request');
    assert.equal(await invalid({ stop: [''] }), 'leyyo.llm.invalid-request');
    assert.equal(
      await invalid({ output: { name: 'a b', schema: { type: 'object' } } }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(
      await invalid({ output: { schema: { type: 'array' } } }),
      'leyyo.llm.invalid-request',
    );
    assert.equal(await invalid({ tools: [tool], toolChoice: { name: 'a' } }), undefined);
  });
});

describe('injection', () => {
  test('[llm-t127] injects a model by its name and by its class', () => {
    @Injectable()
    class ChatService {
      @InjectLlm()
      accessor main!: LlmBase;
      @InjectLlm('summary')
      accessor summary!: LlmBase;
      @InjectLlm(FakeLlm, 'summary')
      accessor typed!: FakeLlm;
      @InjectLlm(OtherLlm, 'summary')
      accessor wrong!: OtherLlm;
    }
    const service = new ChatService();
    const main = FakeLlm.create().configure({}).attach();
    const summary = FakeLlm.create('summary').configure({}).attach();
    assert.equal(service.main, main);
    assert.equal(service.summary, summary);
    assert.equal(service.typed, summary);
    assert.equal(
      testTool.codeOf(() => service.wrong),
      'leyyo.llm.wrong-class',
    );
  });
});

describe('images and files', () => {
  test('[llm-t274] a refused feature names its way out in the message and keeps the fix of its key', async () => {
    const plain = await opened('plain');
    const refusal = async (part: unknown): Promise<DeveloperError> => {
      const e = await testTool.rejectionOf(
        plain.chat({
          messages: [{ role: 'user', content: [{ type: 'text', text: 'See' }, part] }],
        } as LlmChatRequest),
      );
      assert.ok(e instanceof DeveloperError);
      assert.equal(e.code, 'leyyo.llm.not-supported');
      return e;
    };
    const image = await refusal({ type: 'image', url: 'https://example.com/a.png' });
    const file = await refusal({ type: 'file', mediaType: 'application/pdf', data: 'JVBERi0=' });
    assert.ok(image.message.startsWith('This LLM does not take images by URL. Download the image'));
    assert.ok(file.message.startsWith('This LLM does not take files of application/pdf. Send'));
    assert.equal(image.params['fix'], file.params['fix']);
    assert.ok(String(image.params['fix']).startsWith('Leave the feature out of the request'));
  });

  test('[llm-t128] images by URL and files go only to a driver that takes them', async () => {
    const plain = await opened('plain');
    const url = { type: 'image', url: 'https://example.com/a.png' } as const;
    const pdf = { type: 'file', mediaType: 'application/pdf', data: 'JVBERi0=' } as const;
    const ask = (llm: LlmBase, part: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({
          messages: [{ role: 'user', content: [{ type: 'text', text: 'See' }, part] }],
        } as LlmChatRequest),
      );
    assert.equal(await ask(plain, url), 'leyyo.llm.not-supported');
    assert.equal(await ask(plain, pdf), 'leyyo.llm.not-supported');
    const able = FakeLlm.create('able')
      .configure({
        model: 'fake-1',
        takes: { imageUrls: true, fileTypes: ['application/pdf', 'text/*'], fileUrls: true },
      })
      .attach();
    await able.connect();
    assert.equal(await ask(able, url), undefined);
    assert.equal(await ask(able, pdf), undefined);
    const csv = { type: 'file', mediaType: 'text/csv', data: 'YQ==', name: 'a.csv' };
    assert.equal(await ask(able, csv), undefined);
    assert.equal(
      await ask(able, { type: 'file', mediaType: 'image/png', data: 'AAAA' }),
      'leyyo.llm.not-supported',
    );
    const linked = { type: 'file', mediaType: 'application/pdf', url: 'https://x.io/a.pdf' };
    assert.equal(await ask(able, linked), undefined);
    testMatch.same(able.native.prompts.at(-1)?.messages[0]?.content[1], linked);
    const unlinked = FakeLlm.create('unlinked')
      .configure({ model: 'fake-1', takes: { fileTypes: ['application/pdf'] } })
      .attach();
    await unlinked.connect();
    assert.equal(await ask(unlinked, linked), 'leyyo.llm.not-supported');
  });

  test('[llm-t129] image and file parts are well formed', async () => {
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
      assert.equal(await ask(part), 'leyyo.llm.invalid-request');
    }
    assert.equal(
      await ask({ type: 'image', url: 'https://example.com/a', mediaType: 'image/png' }),
      undefined,
    );
    const fileOfModel = {
      messages: [
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: [{ type: 'file', mediaType: 'text/plain', data: 'YQ==' }] },
      ],
    } as unknown as LlmChatRequest;
    assert.equal(
      await testTool.rejectionCodeOf(llm.chat(fileOfModel)),
      'leyyo.llm.invalid-request',
    );
  });
});

describe('reasoning and prompt caching', () => {
  test('[llm-t130] reasoning and caching go only to a driver that takes them', async () => {
    const plain = await opened('plain');
    assert.equal(
      await testTool.rejectionCodeOf(plain.chat({ ...HELLO, reasoning: { effort: 'low' } })),
      'leyyo.llm.not-supported',
    );
    assert.equal(
      await testTool.rejectionCodeOf(plain.chat({ ...HELLO, promptCache: true })),
      'leyyo.llm.not-supported',
    );
    assert.equal(
      await testTool.rejectionCodeOf(plain.chat({ ...HELLO, promptCache: false })),
      undefined,
    );
    const effort = FakeLlm.create('effort')
      .configure({ model: 'fake-1', takes: { reasoning: true, cache: true } })
      .attach();
    await effort.connect();
    const asked: LlmChatRequest = { ...HELLO, reasoning: { effort: 'high' }, promptCache: true };
    assert.equal(await testTool.rejectionCodeOf(effort.chat(asked)), undefined);
    testMatch.like(effort.native.prompts.at(-1), {
      reasoning: { effort: 'high' },
      promptCache: true,
    });
    assert.equal(
      await testTool.rejectionCodeOf(effort.chat({ ...HELLO, reasoning: { budgetTokens: 2048 } })),
      'leyyo.llm.not-supported',
    );
    const budget = FakeLlm.create('budget')
      .configure({ model: 'fake-1', takes: { reasoning: true, budget: true } })
      .attach();
    await budget.connect();
    assert.equal(
      await testTool.rejectionCodeOf(budget.chat({ ...HELLO, reasoning: { budgetTokens: 2048 } })),
      undefined,
    );
    for (const reasoning of [
      { effort: 'extreme' },
      { budgetTokens: 100 },
      { budgetTokens: 2048.5 },
      { effort: 'low', budgetTokens: 2048 },
    ]) {
      const request = { ...HELLO, reasoning } as unknown as LlmChatRequest;
      assert.equal(
        await testTool.rejectionCodeOf(budget.chat(request)),
        'leyyo.llm.invalid-request',
      );
    }
    assert.equal(budget.budgetFor({ effort: 'low' }), 1024);
    assert.equal(budget.budgetFor({}), 4096);
    assert.equal(budget.budgetFor({ budgetTokens: 3000 }), 3000);
  });

  test('[llm-t131] the reasoning of the answer is joined, streamed and kept in its message', async () => {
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
    assert.equal(response.reasoning, 'First second');
    assert.equal(response.text, 'Answer');
    testMatch.same(response.message.content[0], {
      type: 'reasoning',
      text: 'First ',
      signature: 'sig',
    });
    testMatch.same(response.usage, { inputTokens: 4, outputTokens: 9, reasoningTokens: 5 });
    const next = await llm.chat({
      messages: [...HELLO.messages, response.message, { role: 'user', content: 'Go on' }],
    });
    assert.equal(next.text, 'ok');
    assert.equal(next.reasoning, undefined);
    llm.native.replies.push(reply);
    const chunks = await chunksOf(llm.stream(HELLO));
    testMatch.same(chunks.slice(0, 3), [
      { type: 'reasoning', text: 'First ' },
      { type: 'reasoning', text: 'second' },
      { type: 'text', text: 'Answer' },
    ]);
    testMatch.like(chunks.at(-1), { type: 'done', response: { reasoning: 'First second' } });
  });
});

describe('zod schemas', () => {
  const Weather = z.object({
    city: z.string().describe('The city'),
    days: z.number().int().min(1),
  });

  test('[llm-t132] tools and structured output take a zod schema, sent as JSON Schema', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('{"city":"Paris","days":2}'));
    const response = await llm.chat({
      ...HELLO,
      tools: [{ name: 'weather', description: 'The weather', parameters: Weather }],
      output: { schema: Weather },
    });
    testMatch.same(response.output, { city: 'Paris', days: 2 });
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
    testMatch.same(prompt?.tools[0]?.parameters, json);
    testMatch.same(prompt?.output, { name: 'output', schema: json });
    assert.equal(
      await testTool.rejectionCodeOf(llm.chat({ ...HELLO, output: { schema: z.string() } })),
      'leyyo.llm.invalid-request',
    );
  });

  test('[llm-t133] structured output that does not fit the zod schema is LlmOutputError', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('{"city":"Paris","days":0}'));
    const error = await testTool.rejectionOf(llm.chat({ ...HELLO, output: { schema: Weather } }));
    assert.ok(error instanceof LlmOutputError);
    const causes = error.$causes;
    assert.equal(
      causes.some((c) => c instanceof ValidationError),
      true,
    );
  });

  test('[llm-t134] run validates the arguments; a misfit goes back as a failed result', async () => {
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
    testMatch.same(seen, [{ city: 'Paris', days: 2 }]);
    const failed = result.messages[2];
    assert.equal(failed?.role, 'tool');
    testMatch.like(failed.content[0], { id: 'c1', isError: true });
    assert.ok(JSON.stringify(failed.content).includes('$.days'));
    testMatch.like(result.messages[4]?.content[0], { id: 'c2', output: 'sunny' });
  });
});

describe('retries and prices', () => {
  test('[llm-t135] maxRetries is a whole number of at least 0, a price has input and output', () => {
    const make = (options: Record<string, unknown>): string | undefined =>
      testTool.codeOf(() => FakeLlm.create('checked').configure(options).attach());
    assert.equal(make({ maxRetries: -1 }), 'leyyo.llm.invalid-options');
    assert.equal(make({ maxRetries: 1.5 }), 'leyyo.llm.invalid-options');
    assert.equal(make({ prices: { m: { input: 1 } } }), 'leyyo.llm.invalid-options');
    assert.equal(make({ prices: { m: { input: 1, output: -2 } } }), 'leyyo.llm.invalid-options');
    assert.equal(
      make({ prices: { m: { input: 1, output: 2, cachedInput: 'x' } } }),
      'leyyo.llm.invalid-options',
    );
    assert.equal(make({ maxRetries: 0, prices: { m: { input: 1, output: 2 } } }), undefined);
  });

  test('[llm-t136] the usage of a priced model has its cost; run adds the costs up', async () => {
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
    assert.ok(Math.abs((usage.cost ?? NaN) - (0.8 + 0.2 + 0.5 + 1)) < 10 ** -2 / 2);
    testMatch.like(usage, { cachedInputTokens: 400_000, cacheWriteTokens: 200_000 });
    llm.native.replies.push(textReply('b', 'fake-2'));
    assert.ok(Math.abs(((await llm.chat(HELLO)).usage.cost ?? NaN) - 4 / 1_000_000) < 10 ** -2 / 2);
    llm.native.replies.push(textReply('c', 'other'));
    assert.equal((await llm.chat({ ...HELLO, model: 'other' })).usage.cost, undefined);
    llm.native.replies.push(textReply('d', 'fake-2'));
    const run = await llm.run({ ...HELLO, tools: [] });
    testMatch.same(run.usage, { inputTokens: 3, outputTokens: 1, cost: 4 / 1_000_000 });
  });
});

describe('audio', () => {
  test('[llm-t137] recordings go only to a driver that takes their type, by URL with hasAudioUrls', async () => {
    const plain = await opened('plain');
    const wav = { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' } as const;
    const ask = (llm: LlmBase, part: unknown): Promise<string | undefined> =>
      testTool.rejectionCodeOf(
        llm.chat({
          messages: [{ role: 'user', content: [{ type: 'text', text: 'Hear' }, part] }],
        } as LlmChatRequest),
      );
    testMatch.same(plain.audioTypes, []);
    assert.equal(plain.hasAudioUrls, false);
    assert.equal(await ask(plain, wav), 'leyyo.llm.not-supported');
    const able = FakeLlm.create('hearing')
      .configure({ model: 'fake-1', takes: { audioTypes: ['audio/wav', 'audio/mpeg'] } })
      .attach();
    await able.connect();
    assert.equal(await ask(able, wav), undefined);
    testMatch.same(able.native.prompts.at(-1)?.messages[0]?.content[1], wav);
    assert.equal(
      await ask(able, { type: 'audio', mediaType: 'audio/flac', data: 'ZkxhQw==' }),
      'leyyo.llm.not-supported',
    );
    const linked = { type: 'audio', mediaType: 'audio/mpeg', url: 'https://x.io/a.mp3' };
    assert.equal(await ask(able, linked), 'leyyo.llm.not-supported');
    const any = FakeLlm.create('any-audio')
      .configure({ model: 'fake-1', takes: { audioTypes: ['audio/*'], audioUrls: true } })
      .attach();
    await any.connect();
    assert.equal(await ask(any, linked), undefined);
    assert.equal(
      await ask(any, { type: 'audio', mediaType: 'audio/ogg', data: 'T2dnUw==' }),
      undefined,
    );
  });

  test('[llm-t138] audio parts are well formed and come only from the user', async () => {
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
      assert.equal(await ask(part), 'leyyo.llm.invalid-request');
    }
    const audioOfModel = {
      messages: [
        { role: 'user', content: 'Hi' },
        { role: 'assistant', content: [{ type: 'audio', mediaType: 'audio/wav', data: 'AAAA' }] },
      ],
    } as unknown as LlmChatRequest;
    assert.equal(
      await testTool.rejectionCodeOf(llm.chat(audioOfModel)),
      'leyyo.llm.invalid-request',
    );
  });
});

describe('refusals, tool arguments and leaks', () => {
  test('[llm-t139] a refusal of structured output is no output and no LlmOutputError', async () => {
    const llm = await opened();
    llm.native.replies.push({ ...textReply('I cannot help with that'), finish: 'content-filter' });
    const response = await llm.chat({ ...HELLO, output: { schema: { type: 'object' } } });
    assert.equal(response.finish, 'content-filter');
    assert.equal(response.text, 'I cannot help with that');
    assert.equal(response.output, undefined);
  });

  test('[llm-t140] output that is not JSON keeps no parser error quoting the answer', async () => {
    const llm = await opened();
    llm.native.replies.push(textReply('My card is 4111 1111'));
    const error = await testTool.rejectionOf(
      llm.chat({ ...HELLO, output: { schema: { type: 'object' } } }),
    );
    assert.ok(error instanceof LlmOutputError);
    testMatch.like(error.params, { reason: 'not-json' });
    testMatch.same(error.$causes, []);
    assert.ok(!JSON.stringify(error.params).includes('4111'));
  });

  test('[llm-t141] a zod type JSON Schema cannot hold is refused before the call', async () => {
    const llm = await opened();
    const calls = llm.native.calls.length;
    for (const schema of [z.object({ at: z.date() }), z.object({ n: z.bigint() })]) {
      assert.equal(
        await testTool.rejectionCodeOf(llm.chat({ ...HELLO, output: { schema } })),
        'leyyo.llm.invalid-request',
      );
      assert.equal(
        await testTool.rejectionCodeOf(
          llm.run({ ...HELLO, tools: [{ name: 't', description: 'T', parameters: schema }] }),
        ),
        'leyyo.llm.invalid-request',
      );
    }
    assert.equal(llm.native.calls.length, calls);
  });

  test('[llm-t142] tool arguments that are not a JSON object fail the answer; no tool runs', async () => {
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
      assert.ok(error instanceof LlmOutputError);
      testMatch.like(error.params, {
        reason: 'tool-arguments',
        tool: 'add',
      });
      assert.ok(!JSON.stringify(error.params).includes('"n"'));
    }
    assert.equal(runs, 0);
    llm.native.rawArgs = '';
    llm.native.replies.push(textReply('done'));
    assert.equal((await llm.run({ ...HELLO, tools })).response.text, 'done');
    assert.equal(runs, 1);
  });

  test("[llm-t143] a tool's error message never reaches the provider; it is logged", async () => {
    const llm = await opened();
    const error = vi.fn();
    vi.spyOn(
      Logger.prototype as unknown as Record<'error', unknown>,
      'error',
      'get',
    ).mockReturnValue(error);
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
    testMatch.same(result.messages[2]?.content, [
      { type: 'tool-result', id: 'c0', name: 'find', output: 'The tool failed.', isError: true },
    ]);
    assert.ok(!JSON.stringify(llm.native.prompts.at(-1)?.messages).includes('alice'));
    testMatch.same(
      error.mock.calls,
      testMatch.someOf([
        [
          'A tool of the model failed',
          thrown,
          {
            llm: 'main',
            tool: 'find',
            call: 'c0',
          },
        ],
      ]),
    );
  });

  test('[llm-t144] a quota error carries retryAfterMs from retry-after-ms or Retry-After', () => {
    const llm = FakeLlm.create().configure({}).attach();
    const quota = (headers: unknown): unknown =>
      llm.mapError(Object.assign(fakeLibraryError('quota'), { headers }));
    const paramsOf = (e: unknown): Record<string, unknown> => (e as LlmQuotaError).params;
    testMatch.like(paramsOf(quota(new Headers({ 'retry-after-ms': '1500' }))), {
      retryAfterMs: 1500,
    });
    testMatch.like(paramsOf(quota(new Headers({ 'retry-after': '2' }))), {
      retryAfterMs: 2000,
    });
    testMatch.like(paramsOf(quota({ 'retry-after': '3' })), { retryAfterMs: 3000 });
    const date = paramsOf(quota({ 'retry-after': new Date(Date.now() + 60_000).toUTCString() }));
    assert.ok(Number(date['retryAfterMs']) > 50_000);
    assert.ok(!('retryAfterMs' in paramsOf(quota(new Headers()))));
    assert.ok(!('retryAfterMs' in paramsOf(quota({ 'retry-after': 'soon' }))));
  });

  test('[llm-t145] toolCallOf keeps a signature and takes an object or no arguments', () => {
    const llm = FakeLlm.create().configure({}).attach();
    testMatch.same(llm.callOf('c1', 'f', { a: 1 }, 'sig'), {
      type: 'tool-call',
      id: 'c1',
      name: 'f',
      input: { a: 1 },
      signature: 'sig',
    });
    testMatch.same(llm.callOf('c2', 'f', undefined), {
      type: 'tool-call',
      id: 'c2',
      name: 'f',
      input: {},
    });
  });
});

describe('timeouts and abandoned streams', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  /** Never settles; the fake provider stalls after its headers. */
  const stall = (): Promise<void> => new Promise(() => undefined);

  test('[llm-t146] by default a chat stops after 10 minutes, a ping after 15 s, a stream after 2 idle minutes', async () => {
    vi.useFakeTimers();
    const llm = await opened('stalled');
    llm.native.hold = stall;
    const chat = testTool.rejectionOf(llm.chat(HELLO));
    await vi.advanceTimersByTimeAsync(LLM_DEFAULT_TIMEOUT_MS);
    const chatError = await chat;
    assert.ok(chatError instanceof LlmTimeoutError);
    testMatch.like(chatError.params, { op: 'chat', timeoutMs: 600_000 });
    assert.equal(llm.native.prompts.at(-1)?.timeoutMs, 600_000);
    assert.equal(llm.native.prompts.at(-1)?.signal.aborted, true);
    const ping = testTool.rejectionOf(llm.ping());
    await vi.advanceTimersByTimeAsync(LLM_DEFAULT_PING_TIMEOUT_MS);
    const pingError = await ping;
    assert.ok(pingError instanceof LlmTimeoutError);
    testMatch.like(pingError.params, { op: 'ping', timeoutMs: 15_000 });
    testMatch.like(llm.native.checks.at(-1), { timeoutMs: 15_000 });
    assert.equal(llm.native.checks.at(-1)?.signal.aborted, true);
    const stream = testTool.rejectionOf(chunksOf(llm.stream(HELLO)));
    await vi.advanceTimersByTimeAsync(LLM_DEFAULT_STREAM_IDLE_TIMEOUT_MS);
    const streamError = await stream;
    assert.ok(streamError instanceof LlmTimeoutError);
    testMatch.like(streamError.params, {
      op: 'stream',
      timeoutMs: 120_000,
    });
    assert.equal(llm.native.prompts.at(-1)?.timeoutMs, 120_000);
  });

  test('[llm-t147] 0 turns a timeout off; a timeout is a whole number of at least 0', async () => {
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
    assert.equal(settled, false);
    assert.ok(!('timeoutMs' in (llm.native.prompts.at(-1) ?? {})));
    assert.ok(!('timeoutMs' in (llm.native.checks.at(-1) ?? {})));
    controller.abort();
    assert.ok((await chat) instanceof LlmCancelledError);
    for (const key of ['timeoutMs', 'streamIdleTimeoutMs', 'pingTimeoutMs'] as const) {
      assert.equal(
        testTool.codeOf(() =>
          FakeLlm.create(`negative-${String(key.length)}`)
            .configure({ [key]: -1 })
            .attach(),
        ),
        'leyyo.llm.invalid-options',
      );
      assert.equal(
        testTool.codeOf(() =>
          FakeLlm.create(`fraction-${String(key.length)}`)
            .configure({ [key]: 2.5 })
            .attach(),
        ),
        'leyyo.llm.invalid-options',
      );
    }
  });

  test('[llm-t148] the time the caller takes with a chunk never counts toward the idle timeout', async () => {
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
    assert.ok(Array.isArray(chunks));
    assert.equal(chunks.length, 3);
    assert.equal(llm.native.prompts.at(-1)?.signal.aborted, false);
  });

  test('[llm-t149] an error the caller throws into a stream comes back as it is, never mapped or counted', async () => {
    const llm = await opened('thrower');
    const mapError = vi.spyOn(llm, 'mapError');
    const measured = vi.spyOn(llmMetrics, 'measured');
    const stream = llm.stream(HELLO);
    testMatch.same((await stream.next()).value, { type: 'text', text: 'ok' });
    const own = new Error('the client went away');
    assert.equal(await testTool.rejectionOf(stream.throw(own)), own);
    assert.equal(mapError.mock.calls.length, 0);
    assert.ok(
      !measured.mock.calls.some(
        (c) =>
          c[0] === 'thrower' && c[1] === 'stream' && c[2] === 'error' && typeof c[3] === 'number',
      ),
    );
    assert.equal(llm.native.prompts.at(-1)?.signal.aborted, true);
  });

  test('[llm-t150] a caller that stops reading cancels the request; a finished stream does not', async () => {
    const llm = await opened('quitter');
    llm.native.deltas = [
      { type: 'text', text: 'a' },
      { type: 'text', text: 'b' },
      { type: 'reply', reply: textReply('ab') },
    ];
    for await (const chunk of llm.stream(HELLO)) {
      testMatch.same(chunk, { type: 'text', text: 'a' });
      break;
    }
    assert.equal(llm.native.prompts.at(-1)?.signal.aborted, true);
    assert.equal((await chunksOf(llm.stream(HELLO))).length, 3);
    assert.equal(llm.native.prompts.at(-1)?.signal.aborted, false);
  });
});

describe('opening and closing under way', () => {
  /** A fake model whose `open` waits until the returned function is called. */
  function held(name: string): { llm: FakeLlm; release: () => void } {
    const llm = FakeLlm.create(name).configure({ model: 'fake-1' }).attach();
    let release = (): void => undefined;
    llm.openHold = new Promise((resolve) => {
      release = resolve;
    });
    return { llm, release };
  }

  test('[llm-t151] connect calls under way share one open: one client is made', async () => {
    const { llm, release } = held('shared');
    const first = llm.connect();
    const second = llm.connect();
    release();
    await Promise.all([first, second]);
    assert.equal(llm.opens, 1);
    assert.equal(llm.isConnected, true);
  });

  test('[llm-t152] a close during a connect waits for it and closes the client it made', async () => {
    const { llm, release } = held('late');
    const connecting = llm.connect();
    const closing = llm.close();
    release();
    await connecting;
    await closing;
    assert.equal(llm.opens, 1);
    assert.equal(llm.isConnected, false);
  });

  test('[llm-t153] a close during a connect that fails ends without its error', async () => {
    const { llm, release } = held('failing');
    llm.failOpen = fakeLibraryError('unavailable');
    const connecting = testTool.rejectionOf(llm.connect());
    const closing = llm.close();
    release();
    assert.ok((await connecting) instanceof LlmUnavailableError);
    await closing;
    assert.equal(llm.isConnected, false);
  });

  test('[llm-t154] a connection that fails to close is logged as a warning; the others still close', async () => {
    const broken = await opened('broken-close');
    const other = await opened('other-close');
    broken.failClose = fakeLibraryError('other', 'cannot close');
    const lines = logger.$testCapture();
    await new LlmHost().close();
    assert.equal(other.isConnected, false);
    const warned = lines.filter((l) => l.message === 'an llm connection could not be closed');
    assert.equal(warned.length, 1);
    testMatch.like(warned[0]?.fields, { llm: 'broken-close' });
    logger.$testReset();
  });
});
