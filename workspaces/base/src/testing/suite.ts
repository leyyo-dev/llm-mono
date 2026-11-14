import { afterAll, beforeAll, describe, expect, it, type TestContext } from 'vitest';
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
   * Tests the target cannot pass, by their id within the file (`'1.5'` for `[2.1.5]`), with the
   * reason. They are skipped.
   */
  readonly gaps?: Readonly<Record<string, string>>;
}

/** How long a test may take; remote models answer slowly. */
const TIMEOUT_MS = 120_000;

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
export function llmSuite(file: number, target: LlmSuiteTarget): void {
  const n = String(file);
  const suffix = `${String(process.pid)}-${String(Date.now())}`;
  let llm: LlmBase;

  /** `it` with the timeout of a remote model, skipped for a gap of the target. */
  const test =
    (id: string) =>
    (title: string, run: (context: TestContext) => Promise<void>): void => {
      (target.gaps?.[id] === undefined ? it : it.skip)(title, run, TIMEOUT_MS);
    };

  describe(`[${n}.1] chats`, () => {
    beforeAll(async () => {
      llm = target.attach(`suite-${suffix}`);
      await llm.connect();
    }, TIMEOUT_MS);

    afterAll(async () => {
      await llm.close();
    });

    test('1.1')(`[${n}.1.1] ping answers`, async () => {
      await expect(llm.ping()).resolves.toBeUndefined();
    });

    test('1.2')(`[${n}.1.2] a chat gives text, the reason it stopped and the tokens`, async () => {
      const response = await llm.chat({
        system: 'You answer with one word, in lowercase, without punctuation.',
        messages: [{ role: 'user', content: 'Reply with exactly this word: pong' }],
      });
      expect(response.text.toLowerCase()).toContain('pong');
      expect(response.finish).toBe('stop');
      expect(response.toolCalls).toEqual([]);
      expect(response.message.role).toBe('assistant');
      expect(response.message.content[0]).toMatchObject({ type: 'text' });
      expect(response.usage.inputTokens).toBeGreaterThan(0);
      expect(response.usage.outputTokens).toBeGreaterThan(0);
      expect(typeof response.model).toBe('string');
    });

    test('1.3')(`[${n}.1.3] maxTokens cuts the answer with length`, async () => {
      const response = await llm.chat({
        messages: [
          {
            role: 'user',
            content: 'Write the numbers from 1 to 200 in words, separated by spaces.',
          },
        ],
        maxTokens: 5,
      });
      expect(response.finish).toBe('length');
    });

    test('1.4')(`[${n}.1.4] a stream gives text chunks, then the whole answer`, async () => {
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
      expect(texts.length).toBeGreaterThan(0);
      expect(done?.text).toBe(texts.join(''));
      expect(done?.text.toLowerCase()).toContain('three');
      expect(done?.finish).toBe('stop');
    });

    test('1.5')(`[${n}.1.5] the model calls a tool`, async () => {
      const response = await llm.chat({
        messages: [{ role: 'user', content: ASK_WEATHER }],
        tools: [WEATHER],
      });
      expect(response.finish).toBe('tool-calls');
      expect(response.toolCalls).toHaveLength(1);
      expect(response.toolCalls[0]).toMatchObject({ name: 'get_weather' });
      expect(typeof response.toolCalls[0]?.id).toBe('string');
      expect(typeof response.toolCalls[0]?.input).toBe('object');
    });

    test('1.6')(`[${n}.1.6] run gives the tool result back and the model answers`, async () => {
      const result = await llm.run({
        messages: [{ role: 'user', content: ASK_WEATHER }],
        tools: [{ ...WEATHER, execute: () => 'Sunny, 21 degrees Celsius' }],
      });
      expect(result.steps.length).toBeGreaterThanOrEqual(2);
      expect(result.response.toolCalls).toEqual([]);
      expect(result.response.text).toContain('21');
      expect(result.messages.map((m) => m.role)).toEqual(
        expect.arrayContaining(['user', 'assistant', 'tool']),
      );
      expect(result.usage.inputTokens).toBeGreaterThan(0);
    });

    test('1.7')(`[${n}.1.7] structured output is parsed JSON of the schema`, async () => {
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
      expect(typeof output.city).toBe('string');
      expect(typeof output.temperature).toBe('number');
    });

    test('1.8')(`[${n}.1.8] embeddings give one vector per input`, async (context) => {
      if (!llm.hasEmbeddings) {
        context.skip('the provider makes no embeddings');
      }
      const response = await llm.embed({
        inputs: ['The cat sits on the mat', 'The cat sits on the mat', 'Stock prices fell'],
      });
      expect(response.vectors).toHaveLength(3);
      const [a, b] = response.vectors;
      expect(a?.length).toBeGreaterThan(0);
      expect(b).toHaveLength(a?.length ?? 0);
      const cosine = (a ?? []).reduce((sum, v, index) => sum + v * (b?.[index] ?? 0), 0);
      const norm = (v: readonly number[] | undefined): number =>
        Math.sqrt((v ?? []).reduce((sum, x) => sum + x * x, 0));
      expect(cosine / (norm(a) * norm(b))).toBeGreaterThan(0.99);
    });

    test('1.9')(`[${n}.1.9] an unknown model is LlmRequestError`, async () => {
      await expect(
        llm.chat({
          model: target.unknownModel ?? 'leyyo-no-such-model',
          messages: [{ role: 'user', content: 'Hello' }],
        }),
      ).rejects.toThrow(LlmRequestError);
    });

    test('1.10')(`[${n}.1.10] an aborted signal is LlmCancelledError`, async () => {
      const controller = new AbortController();
      controller.abort();
      await expect(
        llm.chat({ messages: [{ role: 'user', content: 'Hello' }], signal: controller.signal }),
      ).rejects.toThrow(LlmCancelledError);
    });
  });

  describe(`[${n}.2] lifecycle`, () => {
    test('2.1')(`[${n}.2.1] a closed model is unavailable`, async () => {
      const closed = target.attach(`closed-${suffix}`);
      await closed.connect();
      await closed.close();
      expect(closed.isConnected).toBe(false);
      await expect(closed.chat({ messages: [{ role: 'user', content: 'Hello' }] })).rejects.toThrow(
        LlmUnavailableError,
      );
    });
  });

  describe(`[${n}.3] zod schemas`, () => {
    let zodded: LlmBase;

    beforeAll(async () => {
      zodded = target.attach(`zod-${suffix}`);
      await zodded.connect();
    }, TIMEOUT_MS);

    afterAll(async () => {
      await zodded.close();
    });

    test('3.1')(`[${n}.3.1] run gives a zod tool its validated arguments`, async () => {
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
      expect(cities.length).toBeGreaterThan(0);
      expect(result.response.toolCalls).toEqual([]);
    });

    test('3.2')(`[${n}.3.2] structured output of a zod schema is validated`, async () => {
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
      expect(typeof output.city).toBe('string');
      expect(typeof output.temperature).toBe('number');
    });
  });
}
