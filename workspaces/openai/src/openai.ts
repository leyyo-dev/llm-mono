import OpenAI, { APIConnectionError, APIError, type ClientOptions } from 'openai';
import type {
  ChatCompletionContentPart,
  ChatCompletionCreateParamsNonStreaming,
  ChatCompletionMessageParam,
  ChatCompletionToolChoiceOption,
} from 'openai/resources/chat/completions';
import type { HookSet } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmQuotaError,
  LlmRequestError,
  LlmSetup,
  LlmUnavailableError,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmFinish,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmHook,
  type LlmSettings,
  type LlmTextPart,
  type LlmToolCallPart,
} from '@leyyo/llm';

import { LlmOpenaiConfig, type LlmOpenaiOptions } from './config/openai.config.ts';

/**
 * The setup of `LlmOpenai` (and of a driver on its protocol): `.configure(...)`, `.native(...)`
 * with the options of the `OpenAI` client (`maxRetries`, `fetch`, `defaultHeaders`, ...; the API
 * key, the address, the organization and the project of the options win), `.attach()`.
 */
export class LlmOpenaiSetup<
  D extends LlmOpenai = LlmOpenai,
  O extends LlmOpenaiOptions = LlmOpenaiOptions,
  L extends ClientOptions = ClientOptions,
> extends LlmSetup<D, O, O, L> {}

/** A tool call while it streams in: its id and name come first, its arguments in pieces. */
interface PendingCall {
  id: string;
  name: string;
  arguments: string;
}

const FINISHES: Readonly<Record<string, LlmFinish>> = {
  stop: 'stop',
  length: 'length',
  tool_calls: 'tool-calls',
  function_call: 'tool-calls',
  content_filter: 'content-filter',
};

/**
 * A model of OpenAI, or of a server with the OpenAI chat API:
 * `LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach()` reads `LLM_OPENAI_*`,
 * `.configure({ apiKey, model: 'gpt-5-mini', embeddingModel: 'text-embedding-3-small' })` takes
 * the options. It runs on the Chat Completions API, which the compatible servers share; drivers of
 * other providers with a compatible API (`@leyyo/llm-qwen`, `@leyyo/llm-azure-openai`) extend it.
 * Structured output is a `json_schema` response format, the limit of the answer
 * `max_completion_tokens`; a driver changes them in `outputOf` and `tokenLimitOf`. The client
 * never reads an environment variable itself: what the options leave out is `null` for it.
 */
export class LlmOpenai<O extends LlmOpenaiOptions = LlmOpenaiOptions> extends LlmBase<OpenAI, O> {
  /** The most texts one request of the provider embeds; longer lists are sent in parts. */
  protected readonly maxEmbedInputs: number = 2048;

  /** The setup of an OpenAI model. */
  static create(name?: string): LlmOpenaiSetup {
    return new LlmOpenaiSetup<LlmOpenai, LlmOpenaiOptions>(
      name,
      (settings, n, library, hooks) =>
        new LlmOpenai<LlmOpenaiOptions>('openai', n, settings, library, hooks),
      LlmOpenaiConfig,
    );
  }

  /** Takes the options of the setup; a driver on the same protocol passes its own `tech`. */
  protected constructor(
    tech: string,
    name: string,
    settings: LlmSettings<O, O>,
    library: ClientOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super(tech, name, settings, library, hooks);
  }

  protected open(): Promise<OpenAI> {
    return Promise.resolve(this.clientOf(this.resolved()));
  }

  /** The client of the options: `.native(...)` with the options over it. */
  protected clientOf(options: O): OpenAI {
    return new OpenAI(
      this.libraryOptionsOf<ClientOptions>(
        {
          apiKey: options.apiKey,
          baseURL: options.baseUrl,
          organization: options.organization,
          project: options.project,
        },
        this.defaultsOf(),
      ),
    );
  }

  /**
   * The options of the client that neither the options nor `.native(...)` give: `null`, so the
   * client reads no environment variable of its own. A driver on the same protocol gives its own
   * address here.
   */
  protected defaultsOf(): Partial<ClientOptions> {
    return { apiKey: null, adminAPIKey: null, baseURL: null, organization: null, project: null };
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected async check(native: OpenAI): Promise<void> {
    await native.models.list();
  }

  protected async complete(native: OpenAI, prompt: LlmPrompt): Promise<LlmReply> {
    const completion = await native.chat.completions.create(this.paramsOf(prompt), {
      signal: prompt.signal,
    });
    const choice = completion.choices[0];
    const content: (LlmTextPart | LlmToolCallPart)[] = [];
    const text = choice?.message.content ?? '';
    if (text !== '') {
      content.push({ type: 'text', text });
    }
    for (const call of choice?.message.tool_calls ?? []) {
      if (call.type === 'function') {
        content.push(this.callOf(call.id, call.function.name, call.function.arguments));
      }
    }
    return {
      model: completion.model,
      content,
      finish: this._finishOf(choice?.finish_reason),
      usage: {
        inputTokens: completion.usage?.prompt_tokens ?? 0,
        outputTokens: completion.usage?.completion_tokens ?? 0,
      },
    };
  }

  protected async *streamReply(native: OpenAI, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await native.chat.completions.create(
      { ...this.paramsOf(prompt), stream: true, stream_options: { include_usage: true } },
      { signal: prompt.signal },
    );
    let model = prompt.model;
    let text = '';
    let finish: string | null | undefined;
    let usage = { inputTokens: 0, outputTokens: 0 };
    const calls: PendingCall[] = [];
    for await (const chunk of stream) {
      model = chunk.model === '' ? model : chunk.model;
      if (chunk.usage != null) {
        usage = {
          inputTokens: chunk.usage.prompt_tokens,
          outputTokens: chunk.usage.completion_tokens,
        };
      }
      const choice = chunk.choices[0];
      if (choice === undefined) {
        continue;
      }
      finish = choice.finish_reason ?? finish;
      const piece = choice.delta.content ?? '';
      if (piece !== '') {
        text += piece;
        yield { type: 'text', text: piece };
      }
      for (const delta of choice.delta.tool_calls ?? []) {
        const call = (calls[delta.index] ??= { id: '', name: '', arguments: '' });
        call.id = delta.id ?? call.id;
        call.name += delta.function?.name ?? '';
        call.arguments += delta.function?.arguments ?? '';
      }
    }
    const content: (LlmTextPart | LlmToolCallPart)[] = [
      ...(text === '' ? [] : [{ type: 'text', text } as const]),
      ...calls.filter((c) => c.name !== '').map((c) => this.callOf(c.id, c.name, c.arguments)),
    ];
    yield { type: 'reply', reply: { model, content, finish: this._finishOf(finish), usage } };
  }

  protected async embedTexts(native: OpenAI, embedding: LlmEmbedding): Promise<LlmEmbedded> {
    const vectors: number[][] = [];
    let model = embedding.model;
    let inputTokens = 0;
    for (let start = 0; start < embedding.inputs.length; start += this.maxEmbedInputs) {
      const response = await native.embeddings.create(
        {
          model: embedding.model,
          input: embedding.inputs.slice(start, start + this.maxEmbedInputs),
          encoding_format: 'float',
          ...(embedding.dimensions === undefined ? {} : { dimensions: embedding.dimensions }),
        },
        { signal: embedding.signal },
      );
      model = response.model;
      inputTokens += response.usage.prompt_tokens;
      vectors.push(...[...response.data].sort((a, b) => a.index - b.index).map((d) => d.embedding));
    }
    return { model, vectors, inputTokens };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    if (e instanceof APIConnectionError) {
      return LlmUnavailableError;
    }
    if (!(e instanceof APIError)) {
      return undefined;
    }
    const given: unknown = e.status;
    const status = typeof given === 'number' ? given : 0;
    if (status === 401 || status === 403) {
      return LlmAuthenticationError;
    }
    if (status === 429) {
      return LlmQuotaError;
    }
    if (status === 400 || status === 404 || status === 413 || status === 422) {
      return LlmRequestError;
    }
    return status === 408 || status >= 500 ? LlmUnavailableError : undefined;
  }

  /** The request of the Chat Completions API. */
  protected paramsOf(prompt: LlmPrompt): ChatCompletionCreateParamsNonStreaming {
    const system: ChatCompletionMessageParam[] =
      prompt.system === undefined ? [] : [{ role: 'system', content: prompt.system }];
    return {
      model: prompt.model,
      messages: [...system, ...prompt.messages.flatMap((m) => this._messagesOf(m))],
      ...(prompt.tools.length === 0
        ? {}
        : {
            tools: prompt.tools.map((t) => ({
              type: 'function',
              function: {
                name: t.name,
                description: t.description,
                parameters: t.parameters ?? { type: 'object', properties: {} },
              },
            })),
            tool_choice: this._toolChoiceOf(prompt),
          }),
      ...(prompt.maxTokens === undefined ? {} : this.tokenLimitOf(prompt.maxTokens)),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { top_p: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop: [...prompt.stop] }),
      ...(prompt.output === undefined ? {} : this.outputOf(prompt.output)),
    };
  }

  /** How the limit of the answer is sent; compatible servers may take `max_tokens` only. */
  protected tokenLimitOf(maxTokens: number): Partial<ChatCompletionCreateParamsNonStreaming> {
    return { max_completion_tokens: maxTokens };
  }

  /** How structured output is asked for. */
  protected outputOf(
    output: NonNullable<LlmPrompt['output']>,
  ): Partial<ChatCompletionCreateParamsNonStreaming> {
    return {
      response_format: {
        type: 'json_schema',
        json_schema: { name: output.name, schema: output.schema, strict: true },
      },
    };
  }

  /** A tool call of the answer, its arguments parsed. */
  protected callOf(id: string, name: string, args: string): LlmToolCallPart {
    let input: Record<string, unknown> = {};
    try {
      const parsed: unknown = JSON.parse(args === '' ? '{}' : args);
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
        input = parsed as Record<string, unknown>;
      }
    } catch {
      // Arguments that are not JSON stay an empty object; the tool's own checks report it.
    }
    return { type: 'tool-call', id, name, input };
  }

  /** The messages of the API for a message: a tool message is one message per result. */
  private _messagesOf(message: LlmPromptMessage): ChatCompletionMessageParam[] {
    switch (message.role) {
      case 'user':
        return [
          {
            role: 'user',
            content: message.content.map((p): ChatCompletionContentPart =>
              p.type === 'text'
                ? { type: 'text', text: p.text }
                : { type: 'image_url', image_url: { url: `data:${p.mediaType};base64,${p.data}` } },
            ),
          },
        ];
      case 'assistant': {
        const text = message.content
          .filter((p) => p.type === 'text')
          .map((p) => p.text)
          .join('');
        const calls = message.content.filter((p) => p.type === 'tool-call');
        return [
          {
            role: 'assistant',
            content: text === '' ? null : text,
            ...(calls.length === 0
              ? {}
              : {
                  tool_calls: calls.map((c) => ({
                    id: c.id,
                    type: 'function',
                    function: { name: c.name, arguments: JSON.stringify(c.input) },
                  })),
                }),
          },
        ];
      }
      case 'tool':
        return message.content.map((r) => ({
          role: 'tool',
          tool_call_id: r.id,
          content: r.isError === true ? `Error: ${r.output}` : r.output,
        }));
    }
  }

  private _toolChoiceOf(prompt: LlmPrompt): ChatCompletionToolChoiceOption {
    const choice = prompt.toolChoice;
    return typeof choice === 'string'
      ? choice
      : { type: 'function', function: { name: choice.name } };
  }

  private _finishOf(reason: string | null | undefined): LlmFinish {
    return FINISHES[reason ?? 'stop'] ?? 'other';
  }
}
