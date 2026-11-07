import type { LlmFinish } from './llm-finish.ts';
import type { LlmToolMode } from './llm-tool-mode.ts';

/** A JSON Schema, as an object: the parameters of a tool, the shape of structured output. */
export type LlmJsonSchema = Readonly<Record<string, unknown>>;

/** A piece of text. */
export interface LlmTextPart {
  /** The kind of the part. */
  readonly type: 'text';
  /** The text. */
  readonly text: string;
}

/** An image, given inline. */
export interface LlmImagePart {
  /** The kind of the part. */
  readonly type: 'image';
  /** The media type: `image/png`, `image/jpeg`, `image/gif` or `image/webp`. */
  readonly mediaType: string;
  /** The bytes of the image in base64. */
  readonly data: string;
}

/** A call of a tool, as the model asked for it. */
export interface LlmToolCall {
  /** The id of the call; the result of the tool names it. */
  readonly id: string;
  /** The name of the tool. */
  readonly name: string;
  /** The arguments, an object of the tool's parameters. */
  readonly input: Readonly<Record<string, unknown>>;
}

/** A call of a tool, in the answer of the model. */
export interface LlmToolCallPart extends LlmToolCall {
  /** The kind of the part. */
  readonly type: 'tool-call';
}

/** What a tool gave back, for the model. */
export interface LlmToolResultPart {
  /** The kind of the part. */
  readonly type: 'tool-result';
  /** The id of the call it answers. */
  readonly id: string;
  /** The name of the tool. */
  readonly name: string;
  /** The result, as text (JSON for structured results). */
  readonly output: string;
  /** Whether the tool failed and `output` says why. */
  readonly isError?: boolean;
}

/** A part of a message. */
export type LlmPart = LlmTextPart | LlmImagePart | LlmToolCallPart | LlmToolResultPart;

/** A message of the user: text and images. */
export interface LlmUserMessage {
  /** Who it is from. */
  readonly role: 'user';
  /** The text, or its parts. */
  readonly content: string | readonly (LlmTextPart | LlmImagePart)[];
}

/** A message of the model: text and calls of tools. */
export interface LlmAssistantMessage {
  /** Who it is from. */
  readonly role: 'assistant';
  /** The text, or its parts. */
  readonly content: string | readonly (LlmTextPart | LlmToolCallPart)[];
}

/** The results of the tools the model called in the message before. */
export interface LlmToolMessage {
  /** Who it is from. */
  readonly role: 'tool';
  /** One result per call. */
  readonly content: readonly LlmToolResultPart[];
}

/** A message of a chat. */
export type LlmMessage = LlmUserMessage | LlmAssistantMessage | LlmToolMessage;

/** A tool the model may call. */
export interface LlmTool {
  /** The name: letters, digits, `_` and `-`, at most 64 characters. */
  readonly name: string;
  /** What the tool does, for the model. */
  readonly description: string;
  /** The JSON Schema of its arguments, an `object` schema; no arguments when not given. */
  readonly parameters?: LlmJsonSchema;
}

/** Structured output: the answer is JSON of the schema. */
export interface LlmOutputSpec {
  /** The name of the shape, letters, digits, `_` and `-`; `output` when not given. */
  readonly name?: string;
  /** The JSON Schema of the answer, an `object` schema. */
  readonly schema: LlmJsonSchema;
}

/** Which tools the model calls: a mode, or `{ name }` for one tool. */
export type LlmToolChoice = LlmToolMode | { readonly name: string };

/** What `chat` and `stream` send. */
export interface LlmChatRequest {
  /** The model; the `model` of `.llm(...)` when not given. */
  readonly model?: string;
  /** The system prompt. */
  readonly system?: string;
  /** The messages so far; at least one, the first from the user. */
  readonly messages: readonly LlmMessage[];
  /** The tools the model may call. */
  readonly tools?: readonly LlmTool[];
  /** Which tools it calls; `auto` when there are tools. */
  readonly toolChoice?: LlmToolChoice;
  /** The most tokens of the answer; the `maxTokens` of `.llm(...)`, or the driver's default. */
  readonly maxTokens?: number;
  /** How random the answer is, 0 to 2; the provider's default when not given. */
  readonly temperature?: number;
  /** Nucleus sampling, above 0 up to 1; the provider's default when not given. */
  readonly topP?: number;
  /** Texts that end the answer where they appear. */
  readonly stop?: readonly string[];
  /** Structured output: the answer is JSON of this schema, parsed into `output`. */
  readonly output?: LlmOutputSpec;
  /** Cancels the call. */
  readonly signal?: AbortSignal;
}

/** The tokens a call used. */
export interface LlmUsage {
  /** The tokens of the prompt. */
  readonly inputTokens: number;
  /** The tokens of the answer. */
  readonly outputTokens: number;
}

/** The answer of `chat`. */
export interface LlmChatResponse {
  /** The model that answered, as the provider names it. */
  readonly model: string;
  /** The answer as a message, its content as parts; append it to continue the chat. */
  readonly message: LlmAssistantMessage & {
    readonly content: readonly (LlmTextPart | LlmToolCallPart)[];
  };
  /** The text of the answer, its text parts joined; `''` when it has none. */
  readonly text: string;
  /** The tools the model called; empty when none. */
  readonly toolCalls: readonly LlmToolCall[];
  /** Why the model stopped. */
  readonly finish: LlmFinish;
  /** The tokens used. */
  readonly usage: LlmUsage;
  /** The parsed JSON of structured output, only when `output` was asked. */
  readonly output?: unknown;
}

/** A piece of a streamed answer: text as it comes, then the whole answer. */
export type LlmChunk =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'done'; readonly response: LlmChatResponse };

/** A tool with the code that runs it, for `run`. */
export interface LlmToolHandler extends LlmTool {
  /**
   * Runs the tool. A string is passed on as it is, anything else as JSON; an error becomes a
   * failed result with its message, and the loop goes on.
   */
  readonly execute: (
    input: Readonly<Record<string, unknown>>,
    context: { readonly call: LlmToolCall; readonly signal?: AbortSignal },
  ) => unknown;
}

/** What `run` sends: a chat whose tools run until the model answers without calling one. */
export interface LlmRunRequest extends Omit<LlmChatRequest, 'tools'> {
  /** The tools; the model may also be given tools without code, which end the loop. */
  readonly tools: readonly (LlmTool | LlmToolHandler)[];
  /** The most chats of the loop; 10 when not given. */
  readonly maxSteps?: number;
}

/** The answer of `run`. */
export interface LlmRunResult {
  /** The last answer: without tool calls, or with calls of tools without code. */
  readonly response: LlmChatResponse;
  /** Every answer of the loop, in order. */
  readonly steps: readonly LlmChatResponse[];
  /** The messages of the request and every message the loop added. */
  readonly messages: readonly LlmMessage[];
  /** The tokens of every step together. */
  readonly usage: LlmUsage;
}

/** What `embed` sends. */
export interface LlmEmbedRequest {
  /** The model; the `embeddingModel` of `.llm(...)` when not given. */
  readonly model?: string;
  /** The texts; one vector each. */
  readonly inputs: readonly string[];
  /** The number of values of each vector, for models that can shorten them. */
  readonly dimensions?: number;
  /** Cancels the call. */
  readonly signal?: AbortSignal;
}

/** The answer of `embed`. */
export interface LlmEmbedResponse {
  /** The model that answered. */
  readonly model: string;
  /** One vector per input, in the order of the inputs. */
  readonly vectors: readonly (readonly number[])[];
  /** The tokens of the inputs; 0 when the provider does not say. */
  readonly inputTokens: number;
}

/** A message as drivers receive it: the content always as parts. */
export type LlmPromptMessage =
  | { readonly role: 'user'; readonly content: readonly (LlmTextPart | LlmImagePart)[] }
  | { readonly role: 'assistant'; readonly content: readonly (LlmTextPart | LlmToolCallPart)[] }
  | { readonly role: 'tool'; readonly content: readonly LlmToolResultPart[] };

/** A chat as drivers receive it: checked, with the defaults filled in. */
export interface LlmPrompt {
  /** The model. */
  readonly model: string;
  /** The system prompt, when given. */
  readonly system?: string;
  /** The messages, their content as parts. */
  readonly messages: readonly LlmPromptMessage[];
  /** The tools; empty for none. */
  readonly tools: readonly LlmTool[];
  /** Which tools are called; `auto` when there are tools, `none` when there are none. */
  readonly toolChoice: LlmToolChoice;
  /** The most tokens of the answer, when given. */
  readonly maxTokens?: number;
  /** The temperature, when given. */
  readonly temperature?: number;
  /** Nucleus sampling, when given. */
  readonly topP?: number;
  /** The stop sequences; empty for none. */
  readonly stop: readonly string[];
  /** Structured output, when asked, its name filled in. */
  readonly output?: Required<LlmOutputSpec>;
  /** Cancels the call: the caller's signal and the timeout together. */
  readonly signal: AbortSignal;
}

/** An answer as drivers give it; the base derives the rest of `LlmChatResponse`. */
export interface LlmReply {
  /** The model that answered. */
  readonly model: string;
  /** The text and the tool calls, in the order of the answer. */
  readonly content: readonly (LlmTextPart | LlmToolCallPart)[];
  /** Why the model stopped. */
  readonly finish: LlmFinish;
  /** The tokens used; 0 where the provider does not say. */
  readonly usage: LlmUsage;
}

/** A piece of a streamed answer as drivers give it: text as it comes, the whole answer last. */
export type LlmDelta =
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'reply'; readonly reply: LlmReply };

/** An embedding as drivers receive it. */
export interface LlmEmbedding {
  /** The model. */
  readonly model: string;
  /** The texts; at least one. */
  readonly inputs: readonly string[];
  /** The number of values of each vector, when given. */
  readonly dimensions?: number;
  /** Cancels the call. */
  readonly signal: AbortSignal;
}
