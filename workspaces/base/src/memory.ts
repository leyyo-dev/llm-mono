import { createHash } from 'node:crypto';
import { LlmRequestError, type LlmErrorClass } from './errors.ts';
import type { LlmFinish } from './llm-finish.ts';
import { LlmModel, type LlmEmbedded } from './model.ts';
import { LlmSetup, type LlmSetupOptions } from './setup.ts';
import type {
  LlmDelta,
  LlmEmbedding,
  LlmJsonSchema,
  LlmPrompt,
  LlmReply,
  LlmTextPart,
  LlmToolCallPart,
} from './types.ts';

/** An answer the memory model is told to give. */
export interface MemoryLlmReply {
  /** The text of the answer. */
  readonly text?: string;
  /** The tools it calls; the id is made when not given. */
  readonly toolCalls?: readonly {
    readonly name: string;
    readonly input?: Readonly<Record<string, unknown>>;
    readonly id?: string;
  }[];
  /** Why it stopped; `tool-calls` with calls, `stop` otherwise. */
  readonly finish?: LlmFinish;
}

/** The state of a memory model; the `native` of `MemoryLlmModel`. */
export interface MemoryLlmData {
  /** Answers to give, in order, before the model answers on its own; a text is a text answer. */
  readonly replies: (string | MemoryLlmReply)[];
  /** Every chat the model received, in order. */
  readonly prompts: LlmPrompt[];
}

/** The options of `.memory(...)`. */
export interface MemoryLlmOptions {
  /** The models it answers as; any model when not given, another one is `LlmRequestError`. */
  readonly models?: readonly string[];
  /** The number of values of a vector when the call gives no `dimensions`; 16 by default. */
  readonly dimensions?: number;
}

/** Options a memory setup collects, by setup method. */
export interface MemoryLlmSetupOptions extends LlmSetupOptions {
  readonly memory?: MemoryLlmOptions;
}

/** The setup of `MemoryLlmModel`: `.llm(...)`, `.memory(...)`, `.attach()`. */
export class MemoryLlmSetup extends LlmSetup<MemoryLlmModel, MemoryLlmSetupOptions> {
  /** Answers in the process; required. */
  memory(options: MemoryLlmOptions = {}): this {
    return this.set('memory', options);
  }
}

/**
 * An LLM in the process, for tests: `MemoryLlmModel.create().llm({ model: 'memory' }).memory()
 * .attach()`. It answers with the replies pushed to `native.replies`, and on its own otherwise:
 * JSON of the schema for structured output (texts `text`, numbers their minimum or 0), a call
 * of a tool when the last user message names it (or a tool is forced), the outputs of the tools
 * after their results, and the last user text otherwise. A word is a token: `maxTokens` cuts the
 * answer to that many words, with `length`. Its embeddings hash the words of a text, so texts
 * that share words are close. It keeps every prompt in `native.prompts`.
 */
export class MemoryLlmModel extends LlmModel<MemoryLlmData> {
  private readonly _models: readonly string[] | undefined;
  private readonly _dimensions: number;
  private _callCount = 0;

  /** The setup of a memory model. */
  static create(name?: string): MemoryLlmSetup {
    return new MemoryLlmSetup(name, (o, n) => new MemoryLlmModel(n, o), ['memory']);
  }

  protected constructor(name: string | undefined, options: Readonly<MemoryLlmSetupOptions>) {
    super('memory', name, options.llm);
    this._models = options.memory?.models;
    this._dimensions = options.memory?.dimensions ?? 16;
  }

  protected open(): Promise<MemoryLlmData> {
    return Promise.resolve({ replies: [], prompts: [] });
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected check(): Promise<void> {
    return Promise.resolve();
  }

  protected complete(native: MemoryLlmData, prompt: LlmPrompt): Promise<LlmReply> {
    return Promise.resolve().then(() => this._replyOf(native, prompt));
  }

  protected async *streamReply(native: MemoryLlmData, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const reply = this._replyOf(native, prompt);
    for (const part of reply.content) {
      if (part.type === 'text') {
        for (const piece of part.text.split(/(?<= )/)) {
          await Promise.resolve();
          yield { type: 'text', text: piece };
        }
      }
    }
    yield { type: 'reply', reply };
  }

  protected embedTexts(_native: MemoryLlmData, embedding: LlmEmbedding): Promise<LlmEmbedded> {
    return Promise.resolve().then(() => this._embeddedOf(embedding));
  }

  /** The vectors of an embedding. */
  private _embeddedOf(embedding: LlmEmbedding): LlmEmbedded {
    this._assertModel(embedding.model);
    const size = embedding.dimensions ?? this._dimensions;
    const vectors = embedding.inputs.map((i) => this._vectorOf(i, size));
    const inputTokens = embedding.inputs.reduce((sum, i) => sum + this._wordsOf(i).length, 0);
    return { model: embedding.model, vectors, inputTokens };
  }

  protected errorClassOf(): LlmErrorClass | undefined {
    return undefined;
  }

  /** The answer to a prompt: the next pushed reply, or one of its own. */
  private _replyOf(native: MemoryLlmData, prompt: LlmPrompt): LlmReply {
    this._assertModel(prompt.model);
    native.prompts.push(prompt);
    const pushed = native.replies.shift();
    const given: MemoryLlmReply =
      pushed === undefined
        ? this._ownReplyOf(prompt)
        : typeof pushed === 'string'
          ? { text: pushed }
          : pushed;
    const calls: LlmToolCallPart[] = (given.toolCalls ?? []).map((c) => ({
      type: 'tool-call',
      id: c.id ?? `call_${String(++this._callCount)}`,
      name: c.name,
      input: c.input ?? {},
    }));
    let text = given.text ?? '';
    let finish: LlmFinish = given.finish ?? (calls.length > 0 ? 'tool-calls' : 'stop');
    for (const stop of prompt.stop) {
      const at = text.indexOf(stop);
      if (at >= 0) {
        text = text.slice(0, at);
        finish = 'stop';
      }
    }
    const words = text.split(/(?<= )/).filter((w) => w !== '');
    if (prompt.maxTokens !== undefined && words.length > prompt.maxTokens) {
      text = words.slice(0, prompt.maxTokens).join('');
      finish = 'length';
    }
    const content: (LlmTextPart | LlmToolCallPart)[] = [
      ...(text === '' ? [] : [{ type: 'text', text } as const]),
      ...calls,
    ];
    let inputTokens = this._wordsOf(prompt.system ?? '').length;
    for (const message of prompt.messages) {
      for (const part of message.content) {
        const said =
          part.type === 'tool-result' ? part.output : part.type === 'text' ? part.text : '';
        inputTokens += this._wordsOf(said).length;
      }
    }
    return {
      model: prompt.model,
      content,
      finish,
      usage: { inputTokens, outputTokens: this._wordsOf(text).length + calls.length },
    };
  }

  /** The answer the model gives on its own. */
  private _ownReplyOf(prompt: LlmPrompt): MemoryLlmReply {
    const last = prompt.messages.at(-1);
    if (last?.role === 'tool') {
      return { text: last.content.map((r) => r.output).join('\n') };
    }
    const userText =
      last?.role === 'user'
        ? last.content
            .filter((p) => p.type === 'text')
            .map((p) => p.text)
            .join(' ')
        : '';
    const choice = prompt.toolChoice;
    if (prompt.tools.length > 0 && choice !== 'none') {
      const tool =
        typeof choice === 'object'
          ? prompt.tools.find((t) => t.name === choice.name)
          : (prompt.tools.find((t) => userText.includes(t.name)) ??
            (choice === 'required' ? prompt.tools[0] : undefined));
      if (tool !== undefined) {
        const input = this._sampleOf(tool.parameters ?? { type: 'object' });
        return { toolCalls: [{ name: tool.name, input: input as Record<string, unknown> }] };
      }
    }
    if (prompt.output !== undefined) {
      return { text: JSON.stringify(this._sampleOf(prompt.output.schema)) };
    }
    return { text: userText };
  }

  /** A value of a JSON Schema: the first of `const`, `enum` and `anyOf`, or one of its type. */
  private _sampleOf(schema: LlmJsonSchema): unknown {
    if ('const' in schema) {
      return schema['const'];
    }
    const options = schema['enum'] ?? schema['anyOf'] ?? schema['oneOf'];
    if (Array.isArray(options) && options.length > 0) {
      const first: unknown = options[0];
      return 'enum' in schema ? first : this._sampleOf(first as LlmJsonSchema);
    }
    const type: unknown = Array.isArray(schema['type']) ? schema['type'][0] : schema['type'];
    switch (type) {
      case 'object': {
        const properties = (schema['properties'] ?? {}) as Readonly<Record<string, LlmJsonSchema>>;
        return Object.fromEntries(
          Object.entries(properties).map(([key, value]) => [key, this._sampleOf(value)]),
        );
      }
      case 'array': {
        const minItems = typeof schema['minItems'] === 'number' ? schema['minItems'] : 0;
        const items = (schema['items'] ?? {}) as LlmJsonSchema;
        return Array.from({ length: minItems }, () => this._sampleOf(items));
      }
      case 'number':
      case 'integer':
        return typeof schema['minimum'] === 'number' ? schema['minimum'] : 0;
      case 'boolean':
        return false;
      case 'null':
        return null;
      default:
        return 'text';
    }
  }

  /** @throws {LlmRequestError} for a model it does not answer as. */
  private _assertModel(model: string): void {
    if (this._models !== undefined && !this._models.includes(model)) {
      throw new LlmRequestError({ llm: this.name, model, reason: 'unknown-model' });
    }
  }

  /** The words of a text, lowercase, without punctuation. */
  private _wordsOf(text: string): string[] {
    return text
      .toLowerCase()
      .split(/[^\p{L}\p{N}]+/u)
      .filter((w) => w !== '');
  }

  /** A unit vector of the words of a text, each word hashed into one of its values. */
  private _vectorOf(text: string, size: number): number[] {
    const vector = new Array<number>(size).fill(0);
    for (const word of this._wordsOf(text)) {
      const hash = createHash('sha1').update(word).digest();
      const index = hash.readUInt32BE(0) % size;
      vector[index] = (vector[index] ?? 0) + ((hash[4] ?? 0) % 2 === 0 ? 1 : -1);
    }
    const norm = Math.sqrt(vector.reduce((sum, v) => sum + v * v, 0));
    return norm === 0
      ? vector.map((_, index) => (index === 0 ? 1 : 0))
      : vector.map((v) => v / norm);
  }
}
