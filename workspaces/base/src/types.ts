import type { z } from '@leyyo/rule-zod';
import type { LlmFinish } from './llm-finish.ts';
import type { LlmReasoningEffort } from './llm-reasoning-effort.ts';
import type { LlmToolMode } from './llm-tool-mode.ts';

/** A JSON Schema, as an object: the parameters of a tool, the shape of structured output. */
export type LlmJsonSchema = Readonly<Record<string, unknown>>;

/**
 * The shape of tool arguments or of structured output: a JSON Schema object, or a zod schema of
 * `@leyyo/rule-zod`, which the base turns into JSON Schema for the provider and validates the
 * values with.
 */
export type LlmSchema<T = unknown> = LlmJsonSchema | z.ZodType<T>;

/** A piece of text. */
export interface LlmTextPart {
  /** The kind of the part. */
  readonly type: 'text';
  /** The text. */
  readonly text: string;
}

/** An image, inline (`data`, with its media type) or by its address (`url`). */
export type LlmImagePart =
  | {
      /** The kind of the part. */
      readonly type: 'image';
      /** The media type: `image/png`, `image/jpeg`, `image/gif` or `image/webp`. */
      readonly mediaType: string;
      /** The bytes of the image in base64. */
      readonly data: string;
      /** Not with `data`. */
      readonly url?: undefined;
    }
  | {
      /** The kind of the part. */
      readonly type: 'image';
      /** The address of the image, `https:`; only drivers with `hasImageUrls` take it. */
      readonly url: string;
      /** The media type, when known; a driver that needs it refuses an image without it. */
      readonly mediaType?: string;
      /** Not with `url`. */
      readonly data?: undefined;
    };

/**
 * A document (a PDF, a text file, ...), inline (`data`) or by its address (`url`). A driver
 * takes the media types of its `fileTypes`, and an address only with `hasFileUrls`.
 */
export type LlmFilePart = {
  /** The kind of the part. */
  readonly type: 'file';
  /** The media type, e.g. `application/pdf`, `text/plain`. */
  readonly mediaType: string;
  /** The name of the file, for providers that show it to the model. */
  readonly name?: string;
} & (
  | {
      /** The bytes of the file in base64. */
      readonly data: string;
      /** Not with `data`. */
      readonly url?: undefined;
    }
  | {
      /** The address of the file, `https:`. */
      readonly url: string;
      /** Not with `url`. */
      readonly data?: undefined;
    }
);

/**
 * A recording (speech, a sound), inline (`data`) or by its address (`url`). A driver takes the
 * media types of its `audioTypes`, and an address only with `hasAudioUrls`.
 */
export type LlmAudioPart = {
  /** The kind of the part. */
  readonly type: 'audio';
  /** The media type, an `audio/*` type: `audio/wav`, `audio/mpeg`, `audio/flac`, ... */
  readonly mediaType: string;
} & (
  | {
      /** The bytes of the recording in base64. */
      readonly data: string;
      /** Not with `data`. */
      readonly url?: undefined;
    }
  | {
      /** The address of the recording, `https:`. */
      readonly url: string;
      /** Not with `url`. */
      readonly data?: undefined;
    }
);

/**
 * The reasoning (thinking) of a model before its answer, as the provider shows it. It stays in
 * the answer's message, so a driver whose provider needs it back (Anthropic signs it) sends it
 * with the next chat; the others leave it out.
 */
export interface LlmReasoningPart {
  /** The kind of the part. */
  readonly type: 'reasoning';
  /** The reasoning text, or its summary; `''` when the provider hides it. */
  readonly text: string;
  /** The provider's signature of the reasoning, sent back with it. */
  readonly signature?: string;
  /** Reasoning the provider gives encrypted (Anthropic's redacted thinking), sent back as it is. */
  readonly data?: string;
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
  /**
   * The provider's signature of the call (Gemini's thought signature), sent back with it; it
   * travels in the message, so a later chat on any process can give it back.
   */
  readonly signature?: string;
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
export type LlmPart =
  | LlmTextPart
  | LlmImagePart
  | LlmFilePart
  | LlmAudioPart
  | LlmReasoningPart
  | LlmToolCallPart
  | LlmToolResultPart;

/** A part of a message of the user. */
export type LlmUserPart = LlmTextPart | LlmImagePart | LlmFilePart | LlmAudioPart;

/** A part of a message of the model. */
export type LlmAssistantPart = LlmReasoningPart | LlmTextPart | LlmToolCallPart;

/** A message of the user: text, images, files and recordings. */
export interface LlmUserMessage {
  /** Who it is from. */
  readonly role: 'user';
  /** The text, or its parts. */
  readonly content: string | readonly LlmUserPart[];
}

/** A message of the model: its reasoning, text and calls of tools. */
export interface LlmAssistantMessage {
  /** Who it is from. */
  readonly role: 'assistant';
  /** The text, or its parts. */
  readonly content: string | readonly LlmAssistantPart[];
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
  /**
   * Its arguments: a JSON Schema `object` schema, or a zod object schema of `@leyyo/rule-zod`
   * (`run` validates the arguments with it); no arguments when not given.
   */
  readonly parameters?: LlmSchema;
}

/** Structured output: the answer is JSON of the schema. */
export interface LlmOutputSpec {
  /** The name of the shape, letters, digits, `_` and `-`; `output` when not given. */
  readonly name?: string;
  /**
   * The shape of the answer: a JSON Schema `object` schema, or a zod object schema of
   * `@leyyo/rule-zod`, which `output` is validated with (and transformed by).
   */
  readonly schema: LlmSchema;
}

/**
 * How a reasoning model thinks before it answers: an effort, or a budget of tokens for the
 * providers that take one (`hasReasoningBudget`); `{}` turns reasoning on with the provider's
 * default. Not both.
 */
export interface LlmReasoning {
  /** How hard it thinks; a provider of budgets gets the budget of the effort. */
  readonly effort?: LlmReasoningEffort;
  /** The most tokens of the reasoning, at least 1024. */
  readonly budgetTokens?: number;
}

/** The price of a model, in a currency of the application's choice per million tokens. */
export interface LlmPrice {
  /** A million tokens of the prompt that the cache did not serve. */
  readonly input: number;
  /** A million tokens of the answer, reasoning included. */
  readonly output: number;
  /** A million tokens of the prompt read from the cache; `input` when not given. */
  readonly cachedInput?: number;
  /** A million tokens of the prompt written to the cache; `input` when not given. */
  readonly cacheWrite?: number;
}

/** Which tools the model calls: a mode, or `{ name }` for one tool. */
export type LlmToolChoice = LlmToolMode | { readonly name: string };

/** What `chat` and `stream` send. */
export interface LlmChatRequest {
  /** The model; the `model` of the options when not given. */
  readonly model?: string;
  /** The system prompt. */
  readonly system?: string;
  /** The messages so far; at least one, the first from the user. */
  readonly messages: readonly LlmMessage[];
  /** The tools the model may call. */
  readonly tools?: readonly LlmTool[];
  /** Which tools it calls; `auto` when there are tools. */
  readonly toolChoice?: LlmToolChoice;
  /** The most tokens of the answer; the `maxTokens` of the options, or the driver's default. */
  readonly maxTokens?: number;
  /** How random the answer is, 0 to 2; the provider's default when not given. */
  readonly temperature?: number;
  /** Nucleus sampling, above 0 up to 1; the provider's default when not given. */
  readonly topP?: number;
  /** Texts that end the answer where they appear. */
  readonly stop?: readonly string[];
  /** Structured output: the answer is JSON of this schema, parsed into `output`. */
  readonly output?: LlmOutputSpec;
  /**
   * Reasoning before the answer, for drivers with `hasReasoning`; the reasoning text comes in
   * `reasoning` of the answer where the provider shows it.
   */
  readonly reasoning?: LlmReasoning;
  /**
   * Caches the prompt's prefix: the system prompt, the tools and every message but the last.
   * Providers with explicit markers (Anthropic, Bedrock) get them there; providers that cache on
   * their own take it as it is. Only drivers with `hasPromptCache`.
   */
  readonly promptCache?: boolean;
  /** Cancels the call. */
  readonly signal?: AbortSignal;
}

/**
 * The tokens a call used. The optional counts are there only when the provider gives them and
 * they are not 0.
 */
export interface LlmUsage {
  /** The tokens of the prompt, those of the cache included. */
  readonly inputTokens: number;
  /** The tokens of the answer, those of the reasoning included. */
  readonly outputTokens: number;
  /** Of the input tokens, those read from the prompt cache. */
  readonly cachedInputTokens?: number;
  /** Of the input tokens, those written to the prompt cache. */
  readonly cacheWriteTokens?: number;
  /** Of the output tokens, those of the reasoning. */
  readonly reasoningTokens?: number;
  /** What the call cost, by the `prices` of the options; only when the model has a price. */
  readonly cost?: number;
}

/** The answer of `chat`. */
export interface LlmChatResponse {
  /** The model that answered, as the provider names it. */
  readonly model: string;
  /** The answer as a message, its content as parts; append it to continue the chat. */
  readonly message: LlmAssistantMessage & {
    readonly content: readonly LlmAssistantPart[];
  };
  /** The text of the answer, its text parts joined; `''` when it has none. */
  readonly text: string;
  /** The reasoning text, its reasoning parts joined; only when the provider showed some. */
  readonly reasoning?: string;
  /** The tools the model called; empty when none. */
  readonly toolCalls: readonly LlmToolCall[];
  /** Why the model stopped. */
  readonly finish: LlmFinish;
  /** The tokens used. */
  readonly usage: LlmUsage;
  /**
   * The parsed JSON of structured output, only when `output` was asked and the model did not
   * refuse; a refusal ends with `finish: 'content-filter'`, its text in `text`.
   */
  readonly output?: unknown;
}

/** A piece of a streamed answer: reasoning and text as they come, then the whole answer. */
export type LlmChunk =
  | { readonly type: 'reasoning'; readonly text: string }
  | { readonly type: 'text'; readonly text: string }
  | { readonly type: 'done'; readonly response: LlmChatResponse };

/**
 * A tool with the code that runs it, for `run`. With a zod schema as `parameters`, `I` is its
 * output (`LlmToolHandler<z.output<typeof Args>>`) and `execute` gets the validated arguments.
 */
export interface LlmToolHandler<I = Readonly<Record<string, unknown>>> extends LlmTool {
  /**
   * Runs the tool. A string is passed on as it is, anything else as JSON; an error becomes a
   * failed result with its message, and the loop goes on. Arguments that do not fit a zod
   * schema never reach it: the model gets a failed result with the violations instead.
   */
  execute(
    input: I,
    context: { readonly call: LlmToolCall; readonly signal?: AbortSignal },
  ): unknown;
}

/** What `run` sends: a chat whose tools run until the model answers without calling one. */
export interface LlmRunRequest extends Omit<LlmChatRequest, 'tools'> {
  /**
   * The tools; the model may also be given tools without code, which end the loop. A handler of
   * typed arguments (`LlmToolHandler<{ city: string }>`) fits: `execute` is a method.
   */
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
  /** The model; the `embeddingModel` of the options when not given. */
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

/** What `rerank` sends. */
export interface LlmRerankRequest {
  /** The model; the `rerankModel` of the options when not given. */
  readonly model?: string;
  /** What the documents are ranked against. */
  readonly query: string;
  /** The texts to rank; at least one. */
  readonly documents: readonly string[];
  /** How many of the best to give back; all by default. */
  readonly topN?: number;
  /** Cancels the call. */
  readonly signal?: AbortSignal;
}

/** A document of the answer of `rerank`. */
export interface LlmRanked {
  /** Its place in the documents of the request. */
  readonly index: number;
  /** How well it fits the query; higher is better, on the provider's scale. */
  readonly score: number;
  /** The document itself. */
  readonly document: string;
}

/** The answer of `rerank`. */
export interface LlmRerankResponse {
  /** The model that answered. */
  readonly model: string;
  /** The documents, the best first; at most `topN`. */
  readonly results: readonly LlmRanked[];
  /** The tokens the provider counted; 0 when it does not say. */
  readonly inputTokens: number;
}

/** A message as drivers receive it: the content always as parts. */
export type LlmPromptMessage =
  | { readonly role: 'user'; readonly content: readonly LlmUserPart[] }
  | { readonly role: 'assistant'; readonly content: readonly LlmAssistantPart[] }
  | { readonly role: 'tool'; readonly content: readonly LlmToolResultPart[] };

/** A tool as drivers receive it: its arguments as JSON Schema. */
export interface LlmPromptTool {
  /** The name. */
  readonly name: string;
  /** What the tool does. */
  readonly description: string;
  /** The JSON Schema of its arguments, an `object` schema; no arguments when not given. */
  readonly parameters?: LlmJsonSchema;
}

/** Structured output as drivers receive it: its name and its JSON Schema. */
export interface LlmPromptOutput {
  /** The name of the shape. */
  readonly name: string;
  /** The JSON Schema of the answer, an `object` schema. */
  readonly schema: LlmJsonSchema;
}

/** A chat as drivers receive it: checked, with the defaults filled in. */
export interface LlmPrompt {
  /** The model. */
  readonly model: string;
  /** The system prompt, when given. */
  readonly system?: string;
  /** The messages, their content as parts. */
  readonly messages: readonly LlmPromptMessage[];
  /** The tools; empty for none. */
  readonly tools: readonly LlmPromptTool[];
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
  readonly output?: LlmPromptOutput;
  /** Reasoning, when asked; never on a driver without `hasReasoning`. */
  readonly reasoning?: LlmReasoning;
  /** Whether the prompt's prefix is cached; never on a driver without `hasPromptCache`. */
  readonly promptCache: boolean;
  /** Cancels the call: the caller's signal, the timeout and an abandoned stream together. */
  readonly signal: AbortSignal;
  /**
   * The timeout of the call for the library, when one is on: `timeoutMs` for `complete` (the
   * whole call), `streamIdleTimeoutMs` for `streamReply` (the wait for each chunk). A driver
   * passes it to its library where the library has the same kind of timeout; the signal stops the
   * call in any case.
   */
  readonly timeoutMs?: number;
}

/** An answer as drivers give it; the base derives the rest of `LlmChatResponse`. */
export interface LlmReply {
  /** The model that answered. */
  readonly model: string;
  /** The reasoning, the text and the tool calls, in the order of the answer. */
  readonly content: readonly LlmAssistantPart[];
  /** Why the model stopped. */
  readonly finish: LlmFinish;
  /** The tokens used; 0 where the provider does not say. No `cost`: the base adds it. */
  readonly usage: Omit<LlmUsage, 'cost'>;
}

/**
 * A piece of a streamed answer as drivers give it: reasoning and text as they come, the whole
 * answer last. An event of the provider that brings neither is given as an empty text: the caller
 * never sees it, and the stream does not count as idle.
 */
export type LlmDelta =
  | { readonly type: 'reasoning'; readonly text: string }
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
  /** Cancels the call: the caller's signal and the timeout together. */
  readonly signal: AbortSignal;
  /** `timeoutMs` of the options, when on, for a library that takes a timeout of its own. */
  readonly timeoutMs?: number;
}

/** A reranking as drivers receive it. */
export interface LlmReranking {
  /** The model. */
  readonly model: string;
  /** What the documents are ranked against; not empty. */
  readonly query: string;
  /** The texts; at least one. */
  readonly documents: readonly string[];
  /** How many of the best to give back, when given. */
  readonly topN?: number;
  /** Cancels the call: the caller's signal and the timeout together. */
  readonly signal: AbortSignal;
  /** `timeoutMs` of the options, when on, for a library that takes a timeout of its own. */
  readonly timeoutMs?: number;
}

/** What a driver's reranking gave: a score per document it returned, in any order. */
export interface LlmReranked {
  /** The model that answered. */
  readonly model: string;
  /** The places of the documents with their scores. */
  readonly results: readonly { readonly index: number; readonly score: number }[];
  /** The tokens the provider counted; 0 when it does not say. */
  readonly inputTokens: number;
}

/** A health check as drivers receive it. */
export interface LlmCheck {
  /** Cancels the check when `pingTimeoutMs` passed. */
  readonly signal: AbortSignal;
  /** `pingTimeoutMs` of the options, when on, for a library that takes a timeout of its own. */
  readonly timeoutMs?: number;
}
