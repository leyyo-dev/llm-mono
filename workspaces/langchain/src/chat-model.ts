import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import {
  BaseChatModel,
  type BaseChatModelCallOptions,
  type BaseChatModelParams,
  type BindToolsInput,
  type ToolChoice,
} from '@langchain/core/language_models/chat_models';
import type {
  BaseLanguageModelInput,
  StructuredOutputMethodOptions,
} from '@langchain/core/language_models/base';
import {
  assembleStructuredOutputPipeline,
  createContentParser,
  createFunctionCallingParser,
} from '@langchain/core/language_models/structured_output';
import {
  AIMessageChunk,
  type AIMessage,
  type AIMessageChunkFields,
  type BaseMessage,
  type ContentBlock,
  type StandardMessageStructure,
  type MessageContent,
  type ToolMessage,
  type UsageMetadata,
} from '@langchain/core/messages';
import type { ToolCallChunk } from '@langchain/core/messages/tool';
import { ChatGenerationChunk, type ChatResult } from '@langchain/core/outputs';
import type { Runnable } from '@langchain/core/runnables';
import { convertToOpenAITool } from '@langchain/core/utils/function_calling';
import { toJsonSchema } from '@langchain/core/utils/json_schema';
import {
  isSerializableSchema,
  type SerializableSchema,
} from '@langchain/core/utils/standard_schema';
import { isInteropZodSchema, type InteropZodType } from '@langchain/core/utils/types';
import type {
  LlmBase,
  LlmChatRequest,
  LlmChatResponse,
  LlmJsonSchema,
  LlmMessage,
  LlmTool,
  LlmToolChoice,
  LlmToolResultPart,
  LlmUsage,
  LlmUserMessage,
} from '@leyyo/llm';
import { langChainShared } from './shared.ts';

/** A part of a message of the user. */
type UserPart = Exclude<LlmUserMessage['content'], string>[number];
/** A part of a message of the model. */
type AssistantPart = LlmChatResponse['message']['content'][number];
/** A reasoning part of a message of the model. */
type ReasoningPart = Extract<AssistantPart, { type: 'reasoning' }>;
/** A content block of a message, as LangChain gives it. */
type Block = Readonly<Record<string, unknown>>;

/** The options of one call of a `LeyyoChatModel`, next to those of every chat model. */
export interface LeyyoChatModelCallOptions extends BaseChatModelCallOptions {
  /** The tools the model may call; `bindTools` sets them. */
  readonly tools?: BindToolsInput[];
  /** Structured output: the answer is JSON of the schema; `withStructuredOutput` sets it. */
  readonly output?: { readonly name?: string; readonly schema: LlmJsonSchema };
  /** Reasoning before the answer, for drivers that reason. */
  readonly reasoning?: LlmChatRequest['reasoning'];
}

/** The fields of a `LeyyoChatModel`: the LLM, the model and the defaults of its calls. */
export interface LeyyoChatModelFields extends BaseChatModelParams {
  /** The Leyyo LLM, by its name in the pool (`llms`) or itself; `main` when not given. */
  readonly llm?: string | LlmBase;
  /** The model of the chats; the `model` of the LLM's options when not given. */
  readonly model?: string;
  /** The most tokens of an answer. */
  readonly maxTokens?: number;
  /** How random the answer is, 0 to 2. */
  readonly temperature?: number;
  /** Nucleus sampling, above 0 up to 1. */
  readonly topP?: number;
  /** Texts that end the answer, when a call gives none. */
  readonly stop?: string[];
}

/**
 * A LangChain chat model over a Leyyo LLM, so chains, agents and `withStructuredOutput` of
 * LangChain run on any driver: `new LeyyoChatModel({ llm: 'summary' })`.
 *
 * It maps system, human, AI and tool messages: text, images, files and recordings (`image_url`
 * with a data or an `https` URL, the standard `image`, `file` and `audio` blocks with base64 data
 * or a URL, a `file` of an `audio/*` type as a recording, OpenAI's `input_audio`), tool calls and
 * their results, reasoning (`reasoning` content blocks, their signatures in `extras`, sent back
 * with the next chat; the `reasoning` call option asks for it), `bindTools`
 * with the tool choice (`any` is `required`), structured output (`jsonSchema` and `jsonMode` ask the
 * LLM for JSON of the schema, `functionCalling` forces a tool), stop texts, the streamed text, the
 * finish reason (`response_metadata.finish_reason`), the usage and the abort signal. Errors of the
 * LLM (`@leyyo/llm`) pass through unchanged; LangChain does not retry them. What a Leyyo request
 * has no place for is refused with the developer error `leyyo.llm.langchain.unsupported`: a system
 * message after the first message, messages of other types, content blocks it does not know, files
 * by an id of the provider, tool calls without an id, invalid tool calls, and tool results that are
 * not text.
 */
export class LeyyoChatModel extends BaseChatModel<LeyyoChatModelCallOptions> {
  /** The name of the class, for LangChain's serialization. */
  static override lc_name(): string {
    return 'LeyyoChatModel';
  }

  /** The model of the chats, when given. */
  readonly model: string | undefined;
  /** The most tokens of an answer, when given. */
  readonly maxTokens: number | undefined;
  /** The temperature, when given. */
  readonly temperature: number | undefined;
  /** Nucleus sampling, when given. */
  readonly topP: number | undefined;
  /** The stop texts of a call that gives none. */
  readonly stop: string[] | undefined;
  private readonly _llm: string | LlmBase | undefined;

  /** Takes the LLM, the model and the defaults of the calls. */
  constructor(fields: LeyyoChatModelFields = {}) {
    super(fields);
    this._llm = fields.llm;
    this.model = fields.model;
    this.maxTokens = fields.maxTokens;
    this.temperature = fields.temperature;
    this.topP = fields.topP;
    this.stop = fields.stop;
  }

  /** The Leyyo LLM under it; looked up at each call when given by its name. */
  get llm(): LlmBase {
    return langChainShared.llmOf(this._llm);
  }

  /** The type of the model, for LangChain. */
  _llmType(): string {
    return 'leyyo';
  }

  /** The chat model with tools bound: `model.bindTools([tool], { tool_choice: 'any' })`. */
  override bindTools(
    tools: BindToolsInput[],
    kwargs?: Partial<LeyyoChatModelCallOptions>,
  ): Runnable<BaseLanguageModelInput, AIMessageChunk, LeyyoChatModelCallOptions> {
    return this.withConfig({ ...kwargs, tools });
  }

  /**
   * The chat model that answers with JSON of the schema (a zod or a JSON schema), parsed and, for
   * zod, validated: `jsonSchema` (the default) and `jsonMode` ask the LLM for structured output,
   * `functionCalling` forces a tool of the schema; `includeRaw` adds the message.
   */
  override withStructuredOutput<
    RunOutput extends Record<string, unknown> = Record<string, unknown>,
  >(
    outputSchema:
      InteropZodType<RunOutput> | SerializableSchema<RunOutput> | Record<string, unknown>,
    config?: StructuredOutputMethodOptions,
  ): Runnable<BaseLanguageModelInput, RunOutput>;
  override withStructuredOutput<
    RunOutput extends Record<string, unknown> = Record<string, unknown>,
  >(
    outputSchema:
      InteropZodType<RunOutput> | SerializableSchema<RunOutput> | Record<string, unknown>,
    config?: StructuredOutputMethodOptions<true>,
  ): Runnable<BaseLanguageModelInput, { raw: BaseMessage; parsed: RunOutput }>;
  override withStructuredOutput<
    RunOutput extends Record<string, unknown> = Record<string, unknown>,
  >(
    outputSchema:
      InteropZodType<RunOutput> | SerializableSchema<RunOutput> | Record<string, unknown>,
    config?: StructuredOutputMethodOptions<boolean>,
  ):
    | Runnable<BaseLanguageModelInput, RunOutput>
    | Runnable<BaseLanguageModelInput, { raw: BaseMessage; parsed: RunOutput }> {
    const schema = (
      isInteropZodSchema(outputSchema) || isSerializableSchema(outputSchema)
        ? toJsonSchema(outputSchema)
        : outputSchema
    ) as LlmJsonSchema;
    const title = schema['title'];
    const given = config?.name ?? (typeof title === 'string' ? title : undefined);
    const method = config?.method ?? 'jsonSchema';
    const format = { kwargs: { method }, schema };
    if (method === 'functionCalling') {
      const name = given ?? 'extract';
      const description = schema['description'];
      const tool = {
        type: 'function',
        function: {
          name,
          description: typeof description === 'string' ? description : 'Gives the answer.',
          parameters: schema,
        },
      };
      return assembleStructuredOutputPipeline<RunOutput>(
        this.bindTools([tool], { tool_choice: name, ls_structured_output_format: format }),
        createFunctionCallingParser<RunOutput>(outputSchema, name),
        config?.includeRaw,
        config?.includeRaw === true ? 'StructuredOutputRunnable' : 'StructuredOutput',
      );
    }
    const llm = this.withConfig({
      output: { schema, ...(given === undefined ? {} : { name: given }) },
      ls_structured_output_format: format,
    });
    return assembleStructuredOutputPipeline<RunOutput>(
      llm,
      createContentParser<RunOutput>(outputSchema),
      config?.includeRaw,
      config?.includeRaw === true ? 'StructuredOutputRunnable' : 'StructuredOutput',
    );
  }

  /**
   * Sends the chat and waits for the whole answer.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported`, and the errors of `LlmBase.chat`.
   */
  async _generate(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
  ): Promise<ChatResult> {
    const response = await this.llm.chat(this._requestOf(messages, options));
    const fields: AIMessageChunkFields<StandardMessageStructure> = {
      content: this._contentOf(response),
      tool_calls: response.toolCalls.map((c) => ({
        id: c.id,
        name: c.name,
        args: { ...c.input },
        type: 'tool_call',
      })),
      usage_metadata: this._usageOf(response.usage),
      response_metadata: { model_name: response.model, finish_reason: response.finish },
    };
    const message = new AIMessageChunk(fields);
    return {
      generations: [
        { text: response.text, message, generationInfo: { finish_reason: response.finish } },
      ],
      llmOutput: {
        tokenUsage: {
          promptTokens: response.usage.inputTokens,
          completionTokens: response.usage.outputTokens,
          totalTokens: response.usage.inputTokens + response.usage.outputTokens,
        },
      },
    };
  }

  /**
   * Sends the chat and gives the answer as it comes: reasoning and text, then a last chunk with
   * the tool calls, the usage, the finish reason and the signatures of the reasoning. Once there is
   * reasoning, the pieces are content blocks with an `index`, so LangChain joins them per block.
   * @yields {ChatGenerationChunk} The reasoning and the text as they come, then the rest.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported`, and the errors of `LlmBase.stream`.
   */
  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    // The index of each reasoning block, and of the block being written.
    const reasonings: number[] = [];
    let block = -1;
    let current: 'reasoning' | 'text' | undefined;
    for await (const chunk of this.llm.stream(this._requestOf(messages, options))) {
      if (chunk.type === 'reasoning') {
        if (current !== 'reasoning') {
          current = 'reasoning';
          reasonings.push(++block);
        }
        yield new ChatGenerationChunk({
          text: '',
          message: new AIMessageChunk({
            content: [{ type: 'reasoning', reasoning: chunk.text, index: block }],
          }),
        });
        continue;
      }
      if (chunk.type === 'text') {
        if (current !== 'text') {
          current = 'text';
          block++;
        }
        const generation = new ChatGenerationChunk({
          text: chunk.text,
          message: new AIMessageChunk({
            content:
              reasonings.length === 0
                ? chunk.text
                : [{ type: 'text', text: chunk.text, index: block }],
          }),
        });
        yield generation;
        await runManager?.handleLLMNewToken(
          chunk.text,
          undefined,
          undefined,
          undefined,
          undefined,
          { chunk: generation },
        );
        continue;
      }
      const response = chunk.response;
      const signed = response.message.content
        .filter((p): p is ReasoningPart => p.type === 'reasoning')
        .flatMap((part, index) => {
          const extras = this._extrasOf(part);
          return extras === undefined
            ? []
            : [{ type: 'reasoning', reasoning: '', index: reasonings[index] ?? ++block, extras }];
        });
      const toolCallChunks: ToolCallChunk[] = response.toolCalls.map((c, index) => ({
        id: c.id,
        name: c.name,
        args: JSON.stringify(c.input),
        index,
        type: 'tool_call_chunk',
      }));
      const last: AIMessageChunkFields<StandardMessageStructure> = {
        content: signed.length === 0 ? '' : signed,
        tool_call_chunks: toolCallChunks,
        usage_metadata: this._usageOf(response.usage),
        response_metadata: { model_name: response.model, finish_reason: response.finish },
      };
      yield new ChatGenerationChunk({
        text: '',
        message: new AIMessageChunk(last),
        generationInfo: { finish_reason: response.finish },
      });
    }
  }

  /**
   * The Leyyo request of the messages and the call options.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported`.
   */
  private _requestOf(messages: BaseMessage[], options: this['ParsedCallOptions']): LlmChatRequest {
    const { system, list } = this._promptOf(messages);
    const tools = (options.tools ?? []).map((t) => this._toolOf(t));
    const toolChoice = this._toolChoiceOf(options.tool_choice);
    const stop = options.stop ?? this.stop ?? [];
    return {
      messages: list,
      ...(this.model === undefined ? {} : { model: this.model }),
      ...(system === undefined ? {} : { system }),
      ...(tools.length === 0 ? {} : { tools }),
      ...(toolChoice === undefined ? {} : { toolChoice }),
      ...(options.output === undefined ? {} : { output: options.output }),
      ...(options.reasoning === undefined ? {} : { reasoning: options.reasoning }),
      ...(this.maxTokens === undefined ? {} : { maxTokens: this.maxTokens }),
      ...(this.temperature === undefined ? {} : { temperature: this.temperature }),
      ...(this.topP === undefined ? {} : { topP: this.topP }),
      ...(stop.length === 0 ? {} : { stop }),
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    };
  }

  /**
   * The system prompt and the messages of a chat.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported`.
   */
  private _promptOf(messages: BaseMessage[]): {
    readonly system?: string;
    readonly list: LlmMessage[];
  } {
    const systems: string[] = [];
    const list: LlmMessage[] = [];
    for (const message of messages) {
      switch (message.type) {
        case 'system':
          if (list.length > 0) {
            throw langChainShared.unsupported(
              'a system message after the first message',
              'Give the system message once, as the first message of the chat.',
            );
          }
          systems.push(this._textOf(message.content, 'a system message'));
          break;
        case 'human':
          list.push({ role: 'user', content: this._userPartsOf(message.content) });
          break;
        case 'ai':
          list.push({ role: 'assistant', content: this._assistantPartsOf(message as AIMessage) });
          break;
        case 'tool': {
          const result = this._resultOf(message as ToolMessage, list);
          const last = list.at(-1);
          if (last?.role === 'tool') {
            list[list.length - 1] = { role: 'tool', content: [...last.content, result] };
          } else {
            list.push({ role: 'tool', content: [result] });
          }
          break;
        }
        default:
          throw langChainShared.unsupported(
            `a ${message.type} message`,
            'Send system, human, AI and tool messages only.',
          );
      }
    }
    return { ...(systems.length === 0 ? {} : { system: systems.join('\n\n') }), list };
  }

  /**
   * The text of a content: the text itself, or its text blocks joined.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported` for another block.
   */
  private _textOf(content: MessageContent, at: string): string {
    if (typeof content === 'string') {
      return content;
    }
    return (content as readonly Block[])
      .map((b) => {
        if (b['type'] !== 'text' || typeof b['text'] !== 'string') {
          throw langChainShared.unsupported(
            `a ${String(b['type'])} block in ${at}`,
            `Give ${at} as text.`,
          );
        }
        return b['text'];
      })
      .join('');
  }

  /**
   * The parts of a message of the user.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported` for a block it does not know.
   */
  private _userPartsOf(content: MessageContent): UserPart[] {
    if (typeof content === 'string') {
      return [{ type: 'text', text: content }];
    }
    return (content as readonly Block[]).map((b): UserPart => {
      switch (b['type']) {
        case 'text':
          if (typeof b['text'] === 'string') {
            return { type: 'text', text: b['text'] };
          }
          break;
        case 'image_url': {
          const given = b['image_url'];
          const url =
            typeof given === 'string'
              ? given
              : (given as { readonly url?: unknown } | undefined)?.url;
          if (typeof url === 'string') {
            return this._fileOf('image', { url });
          }
          break;
        }
        case 'image':
        case 'file':
        case 'audio':
          return this._fileOf(b['type'], b);
        case 'input_audio': {
          const given = (b['input_audio'] ?? {}) as Block;
          if (typeof given['data'] === 'string') {
            const format = typeof given['format'] === 'string' ? given['format'] : 'wav';
            return this._fileOf('audio', {
              data: given['data'],
              mimeType: format === 'mp3' ? 'audio/mpeg' : `audio/${format}`,
            });
          }
          break;
        }
      }
      throw langChainShared.unsupported(
        `a ${String(b['type'])} block in a human message`,
        'Send text, image_url, image, file, audio and input_audio blocks in human messages.',
      );
    });
  }

  /**
   * An image, a file or a recording of a block: base64 data (`data`, `base64`, a data URL) or an
   * `https` URL; the media type from `mimeType` or `mime_type`, or the data URL.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported` for an id of the provider.
   */
  private _fileOf(kind: 'image' | 'file' | 'audio', block: Block): UserPart {
    const metadata = (block['metadata'] ?? {}) as Block;
    const given = block['mimeType'] ?? block['mime_type'];
    let mediaType = typeof given === 'string' ? given : undefined;
    const rawData = block['data'] ?? block['base64'];
    let data =
      typeof rawData === 'string'
        ? rawData
        : rawData instanceof Uint8Array
          ? Buffer.from(rawData).toString('base64')
          : undefined;
    let url = typeof block['url'] === 'string' ? block['url'] : undefined;
    const inline = url === undefined ? undefined : /^data:([^;,]+);base64,(.*)$/s.exec(url);
    if (inline !== undefined && inline !== null) {
      mediaType ??= inline[1];
      data = inline[2];
      url = undefined;
    }
    const source = data !== undefined ? { data } : url !== undefined ? { url } : undefined;
    if (source === undefined) {
      throw langChainShared.unsupported(
        `an ${kind} without data or a URL (an id of the provider)`,
        `Give the ${kind} as base64 data or an https URL.`,
      );
    }
    if (kind === 'audio' || (kind === 'file' && mediaType?.startsWith('audio/') === true)) {
      return { type: 'audio', mediaType: mediaType ?? '', ...source };
    }
    if (kind === 'image' || mediaType?.startsWith('image/') === true) {
      return {
        type: 'image',
        ...(mediaType === undefined ? {} : { mediaType }),
        ...source,
      } as UserPart;
    }
    const name = block['filename'] ?? metadata['filename'] ?? metadata['name'];
    return {
      type: 'file',
      mediaType: mediaType ?? '',
      ...(typeof name === 'string' ? { name } : {}),
      ...source,
    };
  }

  /**
   * The parts of a message of the model: its reasoning, its text and its tool calls.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported`.
   */
  private _assistantPartsOf(message: AIMessage): AssistantPart[] {
    if ((message.invalid_tool_calls ?? []).length > 0) {
      throw langChainShared.unsupported(
        'invalid tool calls',
        'Drop the invalid tool calls of the AI message, or answer them with a new human message.',
      );
    }
    const parts: AssistantPart[] = [];
    const calls = message.tool_calls ?? [];
    const ids = new Set(calls.map((c) => c.id));
    const content: readonly Block[] =
      typeof message.content === 'string'
        ? [{ type: 'text', text: message.content }]
        : message.content;
    for (const b of content) {
      const type = b['type'];
      if (type === 'text' && typeof b['text'] === 'string') {
        if (b['text'] !== '') {
          parts.push({ type: 'text', text: b['text'] });
        }
      } else if (type === 'reasoning' && typeof b['reasoning'] === 'string') {
        const extras = (b['extras'] ?? {}) as Block;
        const signature = extras['signature'];
        const data = extras['data'];
        parts.push({
          type: 'reasoning',
          text: b['reasoning'],
          ...(typeof signature === 'string' ? { signature } : {}),
          ...(typeof data === 'string' ? { data } : {}),
        });
      } else if (
        (type === 'tool_use' || type === 'tool_call') &&
        typeof b['id'] === 'string' &&
        ids.has(b['id'])
      ) {
        // The same call as in tool_calls, which is sent.
      } else {
        throw langChainShared.unsupported(
          `a ${String(type)} block in an AI message`,
          'Keep text, reasoning and the tool calls (tool_calls) in AI messages.',
        );
      }
    }
    for (const call of calls) {
      if (call.id === undefined || call.id === '') {
        throw langChainShared.unsupported(
          `a call of the tool ${call.name} without an id`,
          'Give every tool call an id; the tool message of its result names it.',
        );
      }
      parts.push({ type: 'tool-call', id: call.id, name: call.name, input: { ...call.args } });
    }
    return parts;
  }

  /**
   * The result of a tool; its name from the message, or from the call it answers.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported`.
   */
  private _resultOf(message: ToolMessage, list: readonly LlmMessage[]): LlmToolResultPart {
    const id = message.tool_call_id;
    let name = message.name;
    for (const m of list) {
      if (name === undefined && m.role === 'assistant' && typeof m.content !== 'string') {
        const call = m.content.find((p) => p.type === 'tool-call' && p.id === id);
        name = call?.type === 'tool-call' ? call.name : undefined;
      }
    }
    if (name === undefined) {
      throw langChainShared.unsupported(
        `the result of the unknown tool call ${id}`,
        'Answer a tool call of an earlier AI message, or give the tool message its name.',
      );
    }
    return {
      type: 'tool-result',
      id,
      name,
      output: this._textOf(message.content, 'a tool message'),
      ...(message.status === 'error' ? { isError: true } : {}),
    };
  }

  /**
   * A tool of `bindTools`, through LangChain's own conversion.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported` for a tool of a provider.
   */
  private _toolOf(tool: BindToolsInput): LlmTool {
    const converted = convertToOpenAITool(tool) as {
      readonly type?: string;
      readonly function?: { name: string; description?: string; parameters?: unknown };
    };
    const fn = converted.function;
    if (converted.type !== 'function' || fn === undefined) {
      throw langChainShared.unsupported(
        `a ${String(converted.type)} tool`,
        'Bind function tools: tools of LangChain, their schemas or OpenAI function definitions.',
      );
    }
    return {
      name: fn.name,
      description: fn.description ?? '',
      ...(fn.parameters === undefined ? {} : { parameters: fn.parameters as LlmJsonSchema }),
    };
  }

  /**
   * The tool choice: a mode (`any` is `required`), a tool by its name, or a choice of OpenAI's or
   * Anthropic's shape.
   * @throws {DeveloperError} `leyyo.llm.langchain.unsupported` for another shape.
   */
  private _toolChoiceOf(choice: ToolChoice | undefined): LlmToolChoice | undefined {
    if (choice === undefined) {
      return undefined;
    }
    if (typeof choice === 'string') {
      if (choice === 'auto' || choice === 'none' || choice === 'required') {
        return choice;
      }
      return choice === 'any' ? 'required' : { name: choice };
    }
    const fn = choice['function'] as { readonly name?: unknown } | undefined;
    const name: unknown = fn?.name ?? choice['name'];
    if (typeof name === 'string') {
      return { name };
    }
    throw langChainShared.unsupported(
      'a tool choice of this shape',
      "Choose auto, none, required (or any), a tool's name, or { type: 'function', function: { name } }.",
    );
  }

  /**
   * The content of an answer: its text, or, with reasoning, its reasoning and text blocks; the
   * signature and the encrypted data of the reasoning in the `extras` of its block.
   */
  private _contentOf(response: LlmChatResponse): MessageContent {
    if (!response.message.content.some((p) => p.type === 'reasoning')) {
      return response.text;
    }
    return response.message.content.flatMap((p): ContentBlock[] => {
      switch (p.type) {
        case 'reasoning': {
          const extras = this._extrasOf(p);
          return [
            { type: 'reasoning', reasoning: p.text, ...(extras === undefined ? {} : { extras }) },
          ];
        }
        case 'text':
          return [{ type: 'text', text: p.text }];
        case 'tool-call':
          return [];
      }
    });
  }

  /** The signature and the encrypted data of a reasoning part, when it has them. */
  private _extrasOf(part: ReasoningPart): Record<string, string> | undefined {
    if (part.signature === undefined && part.data === undefined) {
      return undefined;
    }
    return {
      ...(part.signature === undefined ? {} : { signature: part.signature }),
      ...(part.data === undefined ? {} : { data: part.data }),
    };
  }

  /** The usage of LangChain, with the tokens of the cache and of the reasoning. */
  private _usageOf(usage: LlmUsage): UsageMetadata {
    return {
      input_tokens: usage.inputTokens,
      output_tokens: usage.outputTokens,
      total_tokens: usage.inputTokens + usage.outputTokens,
      ...(usage.cachedInputTokens === undefined && usage.cacheWriteTokens === undefined
        ? {}
        : {
            input_token_details: {
              ...(usage.cachedInputTokens === undefined
                ? {}
                : { cache_read: usage.cachedInputTokens }),
              ...(usage.cacheWriteTokens === undefined
                ? {}
                : { cache_creation: usage.cacheWriteTokens }),
            },
          }),
      ...(usage.reasoningTokens === undefined
        ? {}
        : { output_token_details: { reasoning: usage.reasoningTokens } }),
    };
  }
}
