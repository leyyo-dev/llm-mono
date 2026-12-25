import type { HookSet } from '@leyyo/core';
import {
  LlmHttpBase,
  LlmSetup,
  type LlmAssistantPart,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmFinish,
  type LlmHook,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmUserPart,
  type LlmHttpClient,
  type LlmHttpLibrary,
  type LlmReranked,
  type LlmReranking,
  type LlmSettings,
} from '@leyyo/llm';
import { LlmCohereConfig, type LlmCohereOptions } from './config/cohere.config.ts';

/** The answer of the embedding API. */
interface WireEmbeddings {
  readonly embeddings: { readonly float?: number[][] };
  readonly meta?: { readonly billed_units?: { readonly input_tokens?: number } };
}

/** The answer of the rerank API. */
interface WireRerank {
  readonly results: readonly { readonly index: number; readonly relevance_score: number }[];
  readonly meta?: { readonly tokens?: { readonly input_tokens?: number } };
}

/** A call of a tool in a message of the chat API. */
interface WireToolCall {
  readonly id?: string;
  readonly type?: 'function';
  readonly function?: { readonly name?: string; readonly arguments?: string };
}

/** A part of the content of an answer of the chat API. */
interface WireContent {
  readonly type: string;
  readonly text?: string;
  readonly thinking?: string;
}

/** The tokens of an answer of the chat API. */
interface WireUsage {
  readonly tokens?: { readonly input_tokens?: number; readonly output_tokens?: number };
  readonly billed_units?: { readonly input_tokens?: number; readonly output_tokens?: number };
}

/** The answer of the chat API. */
interface WireChat {
  readonly finish_reason?: string;
  readonly message?: {
    readonly content?: readonly WireContent[];
    readonly tool_plan?: string;
    readonly tool_calls?: readonly WireToolCall[];
  };
  readonly usage?: WireUsage;
}

/** An event of a stream of the chat API, the fields the driver reads. */
interface WireEvent {
  readonly type?: string;
  readonly index?: number;
  readonly delta?: {
    readonly finish_reason?: string;
    readonly usage?: WireUsage;
    readonly message?: {
      readonly content?: {
        readonly type?: string;
        readonly text?: string;
        readonly thinking?: string;
      };
      readonly tool_plan?: string;
      readonly tool_calls?: WireToolCall;
    };
  };
}

/** The finish of the chat API's `finish_reason`. */
const FINISHES: Readonly<Record<string, LlmFinish>> = {
  COMPLETE: 'stop',
  STOP_SEQUENCE: 'stop',
  MAX_TOKENS: 'length',
  TOOL_CALL: 'tool-calls',
};

/**
 * The setup of `LlmCohere`: `.configure(...)`, `.native(...)` with `baseUrl`, `headers` and `fetch`
 * (the API key and the address of the options win), `.attach()`.
 */
export class LlmCohereSetup extends LlmSetup<
  LlmCohere,
  LlmCohereOptions,
  LlmCohereOptions,
  LlmHttpLibrary
> {}

/**
 * The Command models, embeddings and reranking of Cohere, on its HTTP API v2 with `fetch` (no
 * library): `LlmCohere.create().configure(LLM_COHERE_CONFIG).attach()` reads `LLM_COHERE_*`,
 * `.configure({ apiKey, model: 'command-a-03-2025', rerankModel: 'rerank-v3.5', embeddingModel:
 * 'embed-v4.0' })` takes the options.
 *
 * Differences from the other drivers:
 * - The chat is `/v2/chat`; a stream is its server-sent events. The answer does not name its
 *   model, so the request's is given.
 * - Cohere has no tool choice `auto` (it is the default) and none by name: `{ name }` sends only
 *   that tool with `tool_choice: 'REQUIRED'`.
 * - The text the model writes before its tool calls is its `tool_plan`: it comes back as the text
 *   of the answer, and the text of an assistant message with tool calls goes back as the plan.
 * - Structured output is a `json_object` response format with the schema.
 * - `reasoning` is `thinking` with a `token_budget` (the budget of the effort, or
 *   `budgetTokens`; the reasoning models); the thinking comes back as reasoning.
 * - Images go inline as data URLs or by their address (the vision models); no files, no audio.
 * - An embedding takes at most 96 texts per request; more go in several requests. The answer does
 *   not name its model, so the request's is given.
 * - `inputType` is Cohere's `input_type` for every embedding of the connection
 *   (`search_document` by default): a service that embeds both documents and queries opens two
 *   connections.
 * - `dimensions` is `output_dimension` (embed-v4.0).
 * - A reranking's tokens are `meta.tokens.input_tokens`; Cohere bills search units.
 * - It sends every call once: `maxRetries` above 0 stops `connect`.
 * - The health check embeds `ping` on the `embeddingModel`, else reranks it on the
 *   `rerankModel`; without either it calls nothing.
 */
export class LlmCohere extends LlmHttpBase<LlmCohereOptions> {
  override readonly hasRerank: boolean = true;
  override readonly hasChat: boolean = true;

  /** @inheritDoc */
  override get hasImageUrls(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasReasoning(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasReasoningBudget(): boolean {
    return true;
  }
  protected readonly defaultBaseUrl: string = 'https://api.cohere.com';
  /** The most texts of one embedding request. */
  protected readonly maxEmbedInputs: number = 96;

  /** The setup of a Cohere connection. */
  static create(name?: string): LlmCohereSetup {
    return new LlmCohereSetup(
      name,
      (settings, n, library, hooks) => new LlmCohere(n, settings, library, hooks),
      LlmCohereConfig,
      'LlmCohere',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmCohereOptions, LlmCohereOptions>,
    library: LlmHttpLibrary | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('cohere', name, settings, library, hooks);
  }

  protected override async complete(native: LlmHttpClient, prompt: LlmPrompt): Promise<LlmReply> {
    const response = await this.post<WireChat>(native, '/v2/chat', this._bodyOf(prompt), prompt);
    const message = response.message ?? {};
    const content: LlmAssistantPart[] = [];
    for (const part of message.content ?? []) {
      if (part.type === 'thinking' && part.thinking !== undefined) {
        content.push({ type: 'reasoning', text: part.thinking });
      } else if (part.type === 'text' && part.text !== undefined && part.text !== '') {
        content.push({ type: 'text', text: part.text });
      }
    }
    if (message.tool_plan !== undefined && message.tool_plan !== '') {
      content.push({ type: 'text', text: message.tool_plan });
    }
    for (const call of message.tool_calls ?? []) {
      content.push(this._callOf(call));
    }
    return {
      model: prompt.model,
      content,
      finish: this._finishOf(response.finish_reason),
      usage: this._usageOf(response.usage),
    };
  }

  protected override async *streamReply(
    native: LlmHttpClient,
    prompt: LlmPrompt,
  ): AsyncIterable<LlmDelta> {
    const events = this.postStream(
      native,
      '/v2/chat',
      { ...this._bodyOf(prompt), stream: true },
      prompt,
    );
    let reasoning = '';
    let text = '';
    let plan = '';
    const calls = new Map<number, { id: string; name: string; arguments: string }>();
    let finish: string | undefined;
    let usage: WireUsage | undefined;
    for await (const given of events) {
      // Every event resets the idle timer of the base, also one that brings no text.
      yield { type: 'text', text: '' };
      const event = given as WireEvent;
      const message = event.delta?.message;
      switch (event.type ?? '') {
        case 'content-delta': {
          const piece = message?.content;
          if (piece?.thinking !== undefined && piece.thinking !== '') {
            reasoning += piece.thinking;
            yield { type: 'reasoning', text: piece.thinking };
          } else if (piece?.text !== undefined && piece.text !== '') {
            text += piece.text;
            yield { type: 'text', text: piece.text };
          }
          break;
        }
        case 'tool-plan-delta':
          if (message?.tool_plan !== undefined && message.tool_plan !== '') {
            plan += message.tool_plan;
            yield { type: 'text', text: message.tool_plan };
          }
          break;
        case 'tool-call-start':
          calls.set(event.index ?? calls.size, {
            id: message?.tool_calls?.id ?? '',
            name: message?.tool_calls?.function?.name ?? '',
            arguments: message?.tool_calls?.function?.arguments ?? '',
          });
          break;
        case 'tool-call-delta': {
          const call = calls.get(event.index ?? calls.size - 1);
          if (call !== undefined) {
            call.arguments += message?.tool_calls?.function?.arguments ?? '';
          }
          break;
        }
        case 'message-end':
          finish = event.delta?.finish_reason ?? 'COMPLETE';
          usage = event.delta?.usage;
          break;
        default:
          break;
      }
    }
    if (finish === undefined) {
      throw this.truncated();
    }
    const content: LlmAssistantPart[] = [
      ...(reasoning === '' ? [] : [{ type: 'reasoning', text: reasoning } as const]),
      ...(text === '' ? [] : [{ type: 'text', text } as const]),
      ...(plan === '' ? [] : [{ type: 'text', text: plan } as const]),
      ...[...calls.values()].map((c) =>
        this._callOf({ id: c.id, function: { name: c.name, arguments: c.arguments } }),
      ),
    ];
    yield {
      type: 'reply',
      reply: {
        model: prompt.model,
        content,
        finish: this._finishOf(finish),
        usage: this._usageOf(usage),
      },
    };
  }

  protected override async embedTexts(
    native: LlmHttpClient,
    embedding: LlmEmbedding,
  ): Promise<LlmEmbedded> {
    const { inputType } = this.resolved();
    const vectors: number[][] = [];
    let inputTokens = 0;
    for (let start = 0; start < embedding.inputs.length; start += this.maxEmbedInputs) {
      const inputs = embedding.inputs.slice(start, start + this.maxEmbedInputs);
      const response = await this.post<WireEmbeddings>(
        native,
        '/v2/embed',
        {
          model: embedding.model,
          texts: inputs,
          input_type: inputType ?? 'search_document',
          embedding_types: ['float'],
          ...(embedding.dimensions === undefined ? {} : { output_dimension: embedding.dimensions }),
        },
        embedding,
      );
      inputTokens += response.meta?.billed_units?.input_tokens ?? 0;
      vectors.push(...(response.embeddings.float ?? []));
    }
    return { model: embedding.model, vectors, inputTokens };
  }

  protected override async rerankDocuments(
    native: LlmHttpClient,
    reranking: LlmReranking,
  ): Promise<LlmReranked> {
    const response = await this.post<WireRerank>(
      native,
      '/v2/rerank',
      {
        model: reranking.model,
        query: reranking.query,
        documents: reranking.documents,
        ...(reranking.topN === undefined ? {} : { top_n: reranking.topN }),
      },
      reranking,
    );
    return {
      model: reranking.model,
      results: response.results.map((r) => ({ index: r.index, score: r.relevance_score })),
      inputTokens: response.meta?.tokens?.input_tokens ?? 0,
    };
  }

  /** The body of a chat request. */
  private _bodyOf(prompt: LlmPrompt): Record<string, unknown> {
    const choice = prompt.toolChoice;
    const tools =
      typeof choice === 'object'
        ? prompt.tools.filter((t) => t.name === choice.name)
        : prompt.tools;
    const messages: unknown[] = [
      ...(prompt.system === undefined ? [] : [{ role: 'system', content: prompt.system }]),
      ...prompt.messages.flatMap((m) => this._messagesOf(m)),
    ];
    return {
      model: prompt.model,
      messages,
      ...(tools.length === 0 || choice === 'none'
        ? {}
        : {
            tools: tools.map((t) => ({
              type: 'function',
              function: {
                name: t.name,
                description: t.description,
                parameters: t.parameters ?? { type: 'object', properties: {} },
              },
            })),
          }),
      ...(choice === 'none' && prompt.tools.length > 0 ? { tool_choice: 'NONE' } : {}),
      ...(choice === 'required' || typeof choice === 'object' ? { tool_choice: 'REQUIRED' } : {}),
      ...(prompt.maxTokens === undefined ? {} : { max_tokens: prompt.maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { p: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stop_sequences: prompt.stop }),
      ...(prompt.output === undefined
        ? {}
        : { response_format: { type: 'json_object', json_schema: prompt.output.schema } }),
      ...(prompt.reasoning === undefined
        ? {}
        : { thinking: { type: 'enabled', token_budget: this.budgetOf(prompt.reasoning) } }),
    };
  }

  /** The messages of the chat API of a message: a tool message is one per result. */
  private _messagesOf(message: LlmPromptMessage): unknown[] {
    switch (message.role) {
      case 'user':
        return [{ role: 'user', content: message.content.map((p) => this._userPartOf(p)) }];
      case 'assistant': {
        const text = message.content.flatMap((p) => (p.type === 'text' ? [p.text] : [])).join('');
        const calls = message.content.flatMap((p) =>
          p.type === 'tool-call'
            ? [
                {
                  id: p.id,
                  type: 'function',
                  function: { name: p.name, arguments: JSON.stringify(p.input) },
                },
              ]
            : [],
        );
        if (calls.length > 0) {
          return [
            {
              role: 'assistant',
              ...(text === '' ? {} : { tool_plan: text }),
              tool_calls: calls,
            },
          ];
        }
        return [{ role: 'assistant', content: [{ type: 'text', text }] }];
      }
      case 'tool':
        return message.content.map((r) => ({
          role: 'tool',
          tool_call_id: r.id,
          content: [{ type: 'document', document: { data: r.output } }],
        }));
    }
  }

  /** A part of a user message; the base lets through only text and images. */
  private _userPartOf(part: LlmUserPart): unknown {
    if (part.type === 'image') {
      const url = part.url ?? `data:${part.mediaType};base64,${part.data}`;
      return { type: 'image_url', image_url: { url } };
    }
    return { type: 'text', text: part.type === 'text' ? part.text : '' };
  }

  /** A tool call of an answer. */
  private _callOf(call: WireToolCall): LlmAssistantPart {
    return this.toolCallOf(call.id ?? '', call.function?.name ?? '', call.function?.arguments);
  }

  private _finishOf(reason: string | undefined): LlmFinish {
    return FINISHES[reason ?? 'COMPLETE'] ?? 'other';
  }

  private _usageOf(usage: WireUsage | undefined): { inputTokens: number; outputTokens: number } {
    return {
      inputTokens: usage?.tokens?.input_tokens ?? usage?.billed_units?.input_tokens ?? 0,
      outputTokens: usage?.tokens?.output_tokens ?? usage?.billed_units?.output_tokens ?? 0,
    };
  }
}
