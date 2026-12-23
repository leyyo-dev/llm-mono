import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  test as vitestTest,
  type TestContext,
} from 'vitest';
import { strict as assert } from 'node:assert';
import { testMatch } from '@leyyo/core/testing';
import { z } from '@leyyo/rule-zod';
import {
  LlmCancelledError,
  LlmRequestError,
  LlmUnavailableError,
  type LlmChatResponse,
  type LlmBase,
  type LlmTool,
  type LlmToolHandler,
} from '@leyyo/llm';
import { LlmSuiteLock } from './suite-lock.ts';

/** What the suite runs on. */
export interface LlmSuiteTarget {
  /**
   * Creates an attached, unopened connection whose options name a small chat `model` (and an
   * `embeddingModel` when the provider makes embeddings); the name is unique per call.
   */
  readonly attach: (name: string) => LlmBase;
  /** A model name the provider does not have; `leyyo-no-such-model` by default. */
  readonly unknownModel?: string;
  /**
   * Tests the target cannot pass, by the key the suite gives them (`'1.5'`), with the
   * reason. They are skipped.
   */
  readonly gaps?: Readonly<Record<string, string>>;
  /**
   * The name of a server that answers one request at a time (a local model on a CPU: Ollama
   * with one slot), the same in every test file that runs the suite against it: the address of
   * the server. The tests of such suites never run at the same moment, in whatever process:
   * each takes the lock of the name (`LlmSuiteLock`) before it starts and gives it back after,
   * so the time of a test is the time of its own requests. Without it the requests of two files
   * queue in the server, and every test pays for the other file's too. Leave it out for a
   * provider that answers requests side by side.
   */
  readonly exclusive?: string;
  /**
   * How long a test of this target may take, in milliseconds; 120000 without it. Only for a
   * target that is measured slow (a local model on a CPU), with the measurement written down
   * where it is set; the other targets keep the default.
   */
  readonly timeoutMs?: number;
}

/** How long a test may take; remote models answer slowly. */
const TIMEOUT_MS = 120_000;

/**
 * How often the limit of a test a test waits for the lock of an `exclusive` target, in its
 * `beforeEach`: a test of another file at its limit, with its hooks. It is no part of the time
 * of the test.
 */
const LOCK_WAIT_TESTS = 2;

const WEATHER: LlmTool = {
  name: 'get_weather',
  description: 'The current weather of a city',
  parameters: {
    type: 'object',
    properties: { city: { type: 'string', description: 'The name of the city' } },
    required: ['city'],
    additionalProperties: false,
  },
};

const ASK_WEATHER = 'What is the weather in Paris now? Use the get_weather tool.';

/**
 * The behaviour every LLM driver must have: `llmSuite(2, { attach })`. The suite opens the
 * model, sends a few short chats and closes it at the end. The prompts ask for answers that
 * every capable model gives the same way; the checks are loose about the wording.
 */
export function llmSuite(_file: number, target: LlmSuiteTarget): void {
  const suffix = `${String(process.pid)}-${String(Date.now())}`;
  const timeoutMs = target.timeoutMs ?? TIMEOUT_MS;
  let llm: LlmBase;

  /** `it` with the timeout of a remote model, skipped for a gap of the target. */
  const test =
    (id: string) =>
    (title: string, run: (context: TestContext) => Promise<void>): void => {
      (target.gaps?.[id] === undefined ? vitestTest : vitestTest.skip)(title, run, timeoutMs);
    };

  if (target.exclusive !== undefined) {
    const lock = new LlmSuiteLock(target.exclusive);
    // The wait is the hook's, not the test's: at most one test of another file runs meanwhile.
    beforeEach(({ signal }) => lock.acquire(signal), LOCK_WAIT_TESTS * timeoutMs);
    afterEach(() => lock.release());
  }

  describe(`chats`, () => {
    beforeAll(async () => {
      llm = target.attach(`suite-${suffix}`);
      await llm.connect();
    }, timeoutMs);

    afterAll(async () => {
      await llm.close();
    });

    test('1.1')(`[llm-t75] ping answers`, async () => {
      await assert.doesNotReject(llm.ping());
    });

    test('1.2')(`[llm-t76] a chat gives text, the reason it stopped and the tokens`, async () => {
      const response = await llm.chat({
        system: 'You answer with one word, in lowercase, without punctuation.',
        messages: [{ role: 'user', content: 'Reply with exactly this word: pong' }],
      });
      assert.ok(response.text.toLowerCase().includes('pong'));
      assert.equal(response.finish, 'stop');
      testMatch.same(response.toolCalls, []);
      assert.equal(response.message.role, 'assistant');
      testMatch.like(response.message.content[0], { type: 'text' });
      assert.ok(response.usage.inputTokens > 0);
      assert.ok(response.usage.outputTokens > 0);
      assert.equal(typeof response.model, 'string');
    });

    test('1.3')(`[llm-t77] maxTokens cuts the answer with length`, async () => {
      const response = await llm.chat({
        messages: [
          {
            role: 'user',
            content: 'Write the numbers from 1 to 200 in words, separated by spaces.',
          },
        ],
        maxTokens: 5,
      });
      assert.equal(response.finish, 'length');
    });

    test('1.4')(`[llm-t78] a stream gives text chunks, then the whole answer`, async () => {
      const texts: string[] = [];
      let done: LlmChatResponse | undefined;
      for await (const chunk of llm.stream({
        messages: [{ role: 'user', content: 'Reply with exactly this text: one two three' }],
      })) {
        if (chunk.type === 'text') {
          texts.push(chunk.text);
        } else if (chunk.type === 'done') {
          done = chunk.response;
        }
      }
      assert.ok(texts.length > 0);
      assert.equal(done?.text, texts.join(''));
      assert.ok(done.text.toLowerCase().includes('three'));
      assert.equal(done.finish, 'stop');
    });

    test('1.5')(`[llm-t79] the model calls a tool`, async () => {
      const response = await llm.chat({
        messages: [{ role: 'user', content: ASK_WEATHER }],
        tools: [WEATHER],
      });
      assert.equal(response.finish, 'tool-calls');
      assert.equal(response.toolCalls.length, 1);
      testMatch.like(response.toolCalls[0], { name: 'get_weather' });
      assert.equal(typeof response.toolCalls[0]?.id, 'string');
      assert.equal(typeof response.toolCalls[0]?.input, 'object');
    });

    test('1.6')(`[llm-t80] run gives the tool result back and the model answers`, async () => {
      const result = await llm.run({
        messages: [{ role: 'user', content: ASK_WEATHER }],
        tools: [{ ...WEATHER, execute: () => 'Sunny, 21 degrees Celsius' }],
      });
      assert.ok(result.steps.length >= 2);
      testMatch.same(result.response.toolCalls, []);
      assert.ok(result.response.text.includes('21'));
      testMatch.same(
        result.messages.map((m) => m.role),
        testMatch.someOf(['user', 'assistant', 'tool']),
      );
      assert.ok(result.usage.inputTokens > 0);
    });

    test('1.7')(`[llm-t81] structured output is parsed JSON of the schema`, async () => {
      const response = await llm.chat({
        messages: [
          {
            role: 'user',
            content: 'In Paris it is 21 degrees today. Give the city and the temperature.',
          },
        ],
        output: {
          name: 'weather',
          schema: {
            type: 'object',
            properties: { city: { type: 'string' }, temperature: { type: 'number' } },
            required: ['city', 'temperature'],
            additionalProperties: false,
          },
        },
      });
      const output = response.output as { city?: unknown; temperature?: unknown };
      assert.equal(typeof output.city, 'string');
      assert.equal(typeof output.temperature, 'number');
    });

    test('1.8')(`[llm-t82] embeddings give one vector per input`, async (context) => {
      if (!llm.hasEmbeddings) {
        context.skip('the provider makes no embeddings');
      }
      const response = await llm.embed({
        inputs: ['The cat sits on the mat', 'The cat sits on the mat', 'Stock prices fell'],
      });
      assert.equal(response.vectors.length, 3);
      const [a, b] = response.vectors;
      assert.ok((a?.length ?? NaN) > 0);
      assert.equal(b?.length, a?.length ?? 0);
      const cosine = (a ?? []).reduce((sum, v, index) => sum + v * (b[index] ?? 0), 0);
      const norm = (v: readonly number[] | undefined): number =>
        Math.sqrt((v ?? []).reduce((sum, x) => sum + x * x, 0));
      assert.ok(cosine / (norm(a) * norm(b)) > 0.99);
    });

    test('1.9')(`[llm-t83] an unknown model is LlmRequestError`, async () => {
      await assert.rejects(
        llm.chat({
          model: target.unknownModel ?? 'leyyo-no-such-model',
          messages: [{ role: 'user', content: 'Hello' }],
        }),
        LlmRequestError,
      );
    });

    test('1.10')(`[llm-t84] an aborted signal is LlmCancelledError`, async () => {
      const controller = new AbortController();
      controller.abort();
      await assert.rejects(
        llm.chat({ messages: [{ role: 'user', content: 'Hello' }], signal: controller.signal }),
        LlmCancelledError,
      );
    });
  });

  describe(`lifecycle`, () => {
    test('2.1')(`[llm-t85] a closed model is unavailable`, async () => {
      const closed = target.attach(`closed-${suffix}`);
      await closed.connect();
      await closed.close();
      assert.equal(closed.isConnected, false);
      await assert.rejects(
        closed.chat({ messages: [{ role: 'user', content: 'Hello' }] }),
        LlmUnavailableError,
      );
    });
  });

  describe(`zod schemas`, () => {
    let zodded: LlmBase;

    beforeAll(async () => {
      zodded = target.attach(`zod-${suffix}`);
      await zodded.connect();
    }, timeoutMs);

    afterAll(async () => {
      await zodded.close();
    });

    test('3.1')(`[llm-t86] run gives a zod tool its validated arguments`, async () => {
      const City = z.object({ city: z.string().describe('The name of the city') });
      const cities: string[] = [];
      const tool: LlmToolHandler<z.output<typeof City>> = {
        name: WEATHER.name,
        description: WEATHER.description,
        parameters: City,
        execute: ({ city }) => {
          cities.push(city);
          return 'Sunny, 21 degrees Celsius';
        },
      };
      const result = await zodded.run({
        messages: [{ role: 'user', content: ASK_WEATHER }],
        tools: [tool],
      });
      assert.ok(cities.length > 0);
      testMatch.same(result.response.toolCalls, []);
    });

    test('3.2')(`[llm-t87] structured output of a zod schema is validated`, async () => {
      const Weather = z.object({ city: z.string(), temperature: z.number() });
      const response = await zodded.chat({
        messages: [
          {
            role: 'user',
            content: 'In Paris it is 21 degrees today. Give the city and the temperature.',
          },
        ],
        output: { name: 'weather', schema: Weather },
      });
      const output = response.output as z.output<typeof Weather>;
      assert.equal(typeof output.city, 'string');
      assert.equal(typeof output.temperature, 'number');
    });
  });
}
