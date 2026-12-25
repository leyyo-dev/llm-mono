import { randomUUID } from 'node:crypto';
import type * as GenaiSdk from '@google/genai';
import type {
  GoogleGenAI,
  ThinkingLevel,
  Content,
  ContentEmbedding,
  GenerateContentConfig,
  GenerateContentParameters,
  GenerateContentResponse,
  GoogleGenAIOptions,
  Part,
  ThinkingConfig,
  ToolConfig,
} from '@google/genai';
import { DeveloperError, networkErrors, type HookSet } from '@leyyo/core';
import {
  LlmAuthenticationError,
  LlmBase,
  LlmSetup,
  LlmUnavailableError,
  type LlmAssistantPart,
  type LlmCheck,
  type LlmDelta,
  type LlmEmbedded,
  type LlmEmbedding,
  type LlmErrorClass,
  type LlmFilePart,
  type LlmFinish,
  type LlmAudioPart,
  type LlmImagePart,
  type LlmPrompt,
  type LlmPromptMessage,
  type LlmReply,
  type LlmHook,
  type LlmReasoning,
  type LlmSettings,
  type LlmTransport,
} from '@leyyo/llm';
import { gcpCredentials } from '@leyyo/cloud-gcp';
import { LlmGoogleConfig, type LlmGoogleOptions } from './config/google.config.ts';
import { googleLibrary } from './google-library.ts';

/**
 * The setup of `LlmGoogle`: `.configure(...)`, `.native(...)` with the options of the `GoogleGenAI`
 * client (`googleAuthOptions`, `httpOptions`, `apiVersion`, ...; the fields of the options win),
 * `.attach()`.
 */
export class LlmGoogleSetup extends LlmSetup<
  LlmGoogle,
  LlmGoogleOptions,
  LlmGoogleOptions,
  GoogleGenAIOptions
> {}

/** The finish reasons of Gemini that are not `stop`. */
const FINISHES: Readonly<Record<string, LlmFinish>> = {
  MAX_TOKENS: 'length',
  SAFETY: 'content-filter',
  RECITATION: 'content-filter',
  BLOCKLIST: 'content-filter',
  PROHIBITED_CONTENT: 'content-filter',
  SPII: 'content-filter',
  IMAGE_SAFETY: 'content-filter',
  IMAGE_PROHIBITED_CONTENT: 'content-filter',
};

/** The audio types Gemini takes, inline and by address. */
const AUDIO_TYPES: readonly string[] = [
  'audio/wav',
  'audio/x-wav',
  'audio/mp3',
  'audio/mpeg',
  'audio/aiff',
  'audio/aac',
  'audio/ogg',
  'audio/flac',
];

/** The prefix of the call ids the driver makes; they are never sent to Gemini. */
const OWN_ID = 'leyyo-call-';

/**
 * The signature Gemini takes for a call whose own signature is unknown (a chat begun elsewhere):
 * it skips the check of the signature.
 */
const SKIP_SIGNATURE = 'skip_thought_signature_validator';

/** The most texts one embedding request of the Gemini API takes. */
const MAX_EMBED_INPUTS = 100;

/** The most single-text embedding requests sent at once. */
const MAX_EMBED_PARALLEL = 10;

/** What the parts of answers give, collected in order. */
interface Collected {
  readonly content: LlmAssistantPart[];
}

/** The thinking levels of Gemini (their keys in `ThinkingLevel`), by the effort of the base. */
const LEVELS = {
  low: 'LOW',
  medium: 'MEDIUM',
  high: 'HIGH',
} as const satisfies Readonly<Record<string, keyof typeof ThinkingLevel>>;

/** Why an answer stopped, gathered over the chunks of a stream. */
interface FinishState {
  readonly hasCandidate: boolean;
  readonly isBlocked: boolean;
  readonly reason?: string;
}

/**
 * A model of Google Gemini, on the Gemini API or on Vertex AI:
 * `LlmGoogle.create().configure(LLM_GOOGLE_CONFIG).attach()` reads `LLM_GOOGLE_*`,
 * `.configure({ apiKey, model: 'gemini-2.5-flash', embeddingModel: 'gemini-embedding-001' })`
 * takes the options, `.configure({ isVertex: true, project, location, model })` for Vertex AI.
 *
 * Differences from the OpenAI driver: the assistant is the `model` role and tool results are
 * `functionResponse` parts of a user turn, their output in `{ output }` (`{ error }` for a failed
 * tool); `required` is the `ANY` mode of function calling, `{ name }` `ANY` with that one
 * function allowed; structured output is `responseMimeType: 'application/json'` with
 * `responseJsonSchema`. Gemini gives no call id on older models, so the driver makes one
 * (`leyyo-call-<uuid>`) and never sends it back. Thinking models sign their function calls; the
 * signature travels in the tool call part (`signature`) of the answer's message and goes back
 * with the call, so any process can continue the chat; a call without one gets Gemini's skip
 * signature. The output tokens include the thinking
 * tokens. Embeddings have no token count on the Gemini API (`inputTokens` is 0).
 *
 * Images, files (PDFs, text) and recordings (WAV, MP3, AIFF, AAC, OGG, FLAC) go inline
 * (`inlineData`) or by their address (`fileData`; an image by address needs its `mediaType`). `reasoning` is `thinkingConfig` with its thoughts:
 * `thinkingBudget` for a budget, `thinkingLevel` for an effort (Gemini 3; Gemini 2.5 takes only
 * budgets); the thought summaries come back as reasoning. Gemini caches prompts on its own
 * (implicit caching): `promptCache` changes nothing, and the cached tokens come in the usage.
 * `maxRetries` is the retry of the client's `httpOptions` (`attempts` one more).
 */
export class LlmGoogle extends LlmBase<GoogleGenAI, LlmGoogleOptions> {
  /** @inheritDoc */
  override get hasImageUrls(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get fileTypes(): readonly string[] {
    return ['application/pdf', 'text/*'];
  }

  /** @inheritDoc */
  override get hasFileUrls(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get audioTypes(): readonly string[] {
    return AUDIO_TYPES;
  }

  /** @inheritDoc */
  override get hasAudioUrls(): boolean {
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

  /** @inheritDoc */
  override get hasPromptCache(): boolean {
    return true;
  }

  private constructor(
    name: string,
    settings: LlmSettings<LlmGoogleOptions, LlmGoogleOptions>,
    library: GoogleGenAIOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('google', name, settings, library, hooks);
  }

  /** The setup of a Google model. */
  static create(name?: string): LlmGoogleSetup {
    return new LlmGoogleSetup(
      name,
      (settings, n, library, hooks) => new LlmGoogle(n, settings, library, hooks),
      LlmGoogleConfig,
      'LlmGoogle',
    );
  }

  /**
   * The address the driver calls, after the options and `.native(...)`, for the transport policy
   * of `@leyyo/core` (common-1660); none when neither gives one (the provider's `https` address).
   */
  protected override transportOf(options: LlmGoogleOptions): readonly LlmTransport[] {
    const http = this.nativeOption('httpOptions') as { readonly baseUrl?: unknown } | undefined;
    const address = options.baseUrl ?? http?.baseUrl;
    return typeof address === 'string' ? [{ address }] : [];
  }

  /**
   * Makes the client. On Vertex AI the credential options of `@leyyo/cloud-gcp` log in, unless
   * `.native({ googleAuthOptions })` gives a login of its own; without either, Application Default
   * Credentials.
   * @throws {DeveloperError} `leyyo.llm.google.repeated-credential` with an `apiKey` and credential
   * options; `leyyo.llm.google.credentials-without-vertex` with credential options on the Gemini
   * API; `leyyo.cloud.gcp.invalid-credentials` when the credentials JSON is not a JSON object.
   */
  protected async open(): Promise<GoogleGenAI> {
    const options = this.resolved();
    const { apiKey, isVertex, project, location, baseUrl, maxRetries } = options;
    const library = this.libraryOptionsOf<GoogleGenAIOptions>(
      { apiKey, vertexai: isVertex, project, location },
      { vertexai: false },
    );
    const googleAuthOptions = await this._authOf(options, library);
    // The address and the retries go into httpOptions, next to what `.native(...)` gave there.
    const httpOptions =
      baseUrl === undefined && maxRetries === undefined
        ? library.httpOptions
        : {
            ...library.httpOptions,
            ...(baseUrl === undefined ? {} : { baseUrl }),
            ...(maxRetries === undefined
              ? {}
              : {
                  retryOptions: { ...library.httpOptions?.retryOptions, attempts: maxRetries + 1 },
                }),
          };
    // Loaded on the first open: an application whose connections never open never loads it.
    const sdk = await googleLibrary.load();
    return new sdk.GoogleGenAI({
      ...library,
      ...(httpOptions === undefined ? {} : { httpOptions }),
      ...(googleAuthOptions === undefined ? {} : { googleAuthOptions }),
    });
  }

  /**
   * The login of Vertex AI from the credential options of `@leyyo/cloud-gcp`; `undefined` without
   * them or when `.native({ googleAuthOptions })` gives one. The project of the credentials is
   * `projectId`, else `project`.
   * @throws {DeveloperError} as `open`.
   */
  private async _authOf(
    options: LlmGoogleOptions,
    library: GoogleGenAIOptions,
  ): Promise<GoogleGenAIOptions['googleAuthOptions']> {
    if (!gcpCredentials.hasSource(options)) {
      return undefined;
    }
    if (options.apiKey !== undefined) {
      throw new DeveloperError(
        'leyyo.llm.google.repeated-credential',
        'A Google model takes an API key or credential options, not both',
        {
          llm: this.name,
          hint: 'The client logs in one way: the API key of the Gemini API (or Vertex AI express mode), or a Google Cloud identity.',
          fix: `Keep one on the "${this.name}" connection: LLM_GOOGLE_API_KEY, or LLM_GOOGLE_CREDENTIALS_JSON / LLM_GOOGLE_IMPERSONATE_SERVICE_ACCOUNT.`,
        },
      );
    }
    if (options.isVertex !== true) {
      throw new DeveloperError(
        'leyyo.llm.google.credentials-without-vertex',
        'Google Cloud credentials work only with Vertex AI',
        {
          llm: this.name,
          hint: 'The Gemini API takes only an API key; a Google Cloud identity logs in to Vertex AI.',
          fix: `Set LLM_GOOGLE_IS_VERTEX=true (or .configure({ isVertex: true })) on the "${this.name}" connection, or use LLM_GOOGLE_API_KEY.`,
        },
      );
    }
    if (library.googleAuthOptions !== undefined) {
      return undefined;
    }
    const projectId = options.projectId ?? options.project;
    const auth = await gcpCredentials.authOf({
      ...options,
      ...(projectId === undefined ? {} : { projectId }),
    });
    // The client of cloud-gcp's google-auth-library; @google/genai may bring another copy of the
    // library, whose classes are the same shape but not the same type.
    return {
      authClient: (await auth.getClient()) as unknown as NonNullable<
        NonNullable<GoogleGenAIOptions['googleAuthOptions']>['authClient']
      >,
    };
  }

  protected shut(): Promise<void> {
    return Promise.resolve();
  }

  protected async check(native: GoogleGenAI, check: LlmCheck): Promise<void> {
    await native.models.list({
      config: { pageSize: 1, abortSignal: check.signal, ...this._httpTimeoutOf(check) },
    });
  }

  protected async complete(native: GoogleGenAI, prompt: LlmPrompt): Promise<LlmReply> {
    // Loaded already, when the connection opened.
    const params = this._paramsOf(prompt, await googleLibrary.load());
    const response = await native.models.generateContent({
      ...params,
      config: { ...params.config, ...this._httpTimeoutOf(prompt) },
    });
    const collected: Collected = { content: [] };
    this._collect(response, collected);
    return {
      model: response.modelVersion ?? prompt.model,
      content: collected.content,
      finish: this._finishOf(this._stateOf(response, undefined), collected),
      usage: this._usageOf(response),
    };
  }

  protected async *streamReply(native: GoogleGenAI, prompt: LlmPrompt): AsyncIterable<LlmDelta> {
    const stream = await native.models.generateContentStream(
      this._paramsOf(prompt, await googleLibrary.load()),
    );
    const collected: Collected = { content: [] };
    let state: FinishState | undefined;
    let model = prompt.model;
    let usage: LlmReply['usage'] = { inputTokens: 0, outputTokens: 0 };
    for await (const chunk of stream) {
      // Every event resets the idle timer of the base, also one that brings no text.
      yield { type: 'text', text: '' };
      model = chunk.modelVersion ?? model;
      if (chunk.usageMetadata !== undefined) {
        usage = this._usageOf(chunk);
      }
      yield* this._collect(chunk, collected);
      state = this._stateOf(chunk, state);
    }
    // A candidate ends with its finish reason (a blocked prompt has no candidate); a body closed
    // before it, or before any chunk, is a cut answer, never STOP.
    if (state === undefined || (state.hasCandidate && state.reason === undefined)) {
      throw this.truncated();
    }
    const finish = this._finishOf(state, collected);
    yield { type: 'reply', reply: { model, content: collected.content, finish, usage } };
  }

  protected async embedTexts(native: GoogleGenAI, embedding: LlmEmbedding): Promise<LlmEmbedded> {
    const { model, inputs, dimensions, signal } = embedding;
    const config = {
      abortSignal: signal,
      ...this._httpTimeoutOf(embedding),
      ...(dimensions === undefined ? {} : { outputDimensionality: dimensions }),
    };
    const embed = async (texts: readonly string[]): Promise<ContentEmbedding[]> => {
      const response = await native.models.embedContent({
        model,
        // Contents, not strings: the SDK joins strings into one content for some models.
        contents: texts.map((text): Content => ({ role: 'user', parts: [{ text }] })),
        config,
      });
      return response.embeddings ?? [];
    };
    // Vertex AI embeds one text per request with its Gemini models.
    const size = native.vertexai && model.includes('gemini') ? 1 : MAX_EMBED_INPUTS;
    const batches: string[][] = [];
    for (let start = 0; start < inputs.length; start += size) {
      batches.push(inputs.slice(start, start + size));
    }
    const embeddings: ContentEmbedding[] = [];
    const parallel = size === 1 ? MAX_EMBED_PARALLEL : 1;
    for (let start = 0; start < batches.length; start += parallel) {
      const done = await Promise.all(batches.slice(start, start + parallel).map(embed));
      embeddings.push(...done.flat());
    }
    return {
      model,
      vectors: embeddings.map((e) => e.values ?? []),
      inputTokens: embeddings.reduce((sum, e) => sum + (e.statistics?.tokenCount ?? 0), 0),
    };
  }

  protected errorClassOf(e: unknown): LlmErrorClass | undefined {
    // Not loaded yet: the error cannot be one of the library.
    const sdk = googleLibrary.loaded;
    if (sdk !== undefined && e instanceof sdk.ApiError) {
      return this._statusClassOf(e.status, e.message);
    }
    return this._isNetworkError(e) ? LlmUnavailableError : undefined;
  }

  /** The error class of an HTTP status; the Gemini API refuses a wrong key with 400. */
  private _statusClassOf(status: number, message: string): LlmErrorClass | undefined {
    if (/API_KEY_INVALID|API key not valid/.test(message)) {
      return LlmAuthenticationError;
    }
    return this.statusClassOf(status);
  }

  /** Whether `fetch` failed to reach the server: `fetch failed` or a network error code. */
  private _isNetworkError(e: unknown): boolean {
    for (let error: unknown = e, depth = 0; depth < 5; depth++) {
      if (typeof error !== 'object' || error === null) {
        return false;
      }
      const { code, message } = error as { code?: unknown; message?: unknown };
      if (
        (typeof code === 'string' && networkErrors.codes.has(code)) ||
        (error instanceof TypeError && typeof message === 'string' && message === 'fetch failed')
      ) {
        return true;
      }
      error = (error as { cause?: unknown }).cause;
    }
    return false;
  }

  /**
   * The timeout of a call for the library, when one is on, as `httpOptions` of the request (over
   * those of the client). The SDK keeps it running while the body is read, so it bounds a whole
   * call and is never given to a stream; the SDK has no timeout otherwise and turns off the
   * timeouts of Node's fetch.
   */
  private _httpTimeoutOf(call: { timeoutMs?: number }): { httpOptions?: { timeout: number } } {
    return call.timeoutMs === undefined ? {} : { httpOptions: { timeout: call.timeoutMs } };
  }

  /** The request of `generateContent`; `sdk` is the loaded module of `@google/genai`. */
  private _paramsOf(prompt: LlmPrompt, sdk: typeof GenaiSdk): GenerateContentParameters {
    const config: GenerateContentConfig = {
      abortSignal: prompt.signal,
      ...(prompt.system === undefined ? {} : { systemInstruction: prompt.system }),
      ...(prompt.tools.length === 0
        ? {}
        : {
            tools: [
              {
                functionDeclarations: prompt.tools.map((t) => ({
                  name: t.name,
                  description: t.description,
                  ...(t.parameters === undefined ? {} : { parametersJsonSchema: t.parameters }),
                })),
              },
            ],
            toolConfig: this._toolConfigOf(prompt, sdk),
          }),
      ...(prompt.maxTokens === undefined ? {} : { maxOutputTokens: prompt.maxTokens }),
      ...(prompt.temperature === undefined ? {} : { temperature: prompt.temperature }),
      ...(prompt.topP === undefined ? {} : { topP: prompt.topP }),
      ...(prompt.stop.length === 0 ? {} : { stopSequences: [...prompt.stop] }),
      ...(prompt.output === undefined
        ? {}
        : { responseMimeType: 'application/json', responseJsonSchema: prompt.output.schema }),
      ...(prompt.reasoning === undefined
        ? {}
        : { thinkingConfig: this._thinkingOf(prompt.reasoning, sdk) }),
    };
    return {
      model: prompt.model,
      contents: prompt.messages.map((m) => this._contentOf(m)),
      config,
    };
  }

  /** The thinking of a request: its thoughts included, a budget or a level. */
  private _thinkingOf(reasoning: LlmReasoning, sdk: typeof GenaiSdk): ThinkingConfig {
    const { budgetTokens, effort } = reasoning;
    return {
      includeThoughts: true,
      ...(budgetTokens === undefined ? {} : { thinkingBudget: budgetTokens }),
      ...(effort === undefined ? {} : { thinkingLevel: sdk.ThinkingLevel[LEVELS[effort]] }),
    };
  }

  /**
   * The part of an image or a file: inline, or by its address.
   * @throws {DeveloperError} `leyyo.llm.google.no-media-type` for an image by address without one.
   */
  private _mediaOf(part: LlmImagePart | LlmFilePart | LlmAudioPart): Part {
    if (part.url === undefined) {
      return { inlineData: { mimeType: part.mediaType, data: part.data } };
    }
    if (part.mediaType === undefined) {
      throw new DeveloperError(
        'leyyo.llm.google.no-media-type',
        'Gemini needs the media type of an image by URL',
        {
          llm: this.name,
          hint: 'Gemini reads a file by its address (fileData) only with its media type; it does not guess it from the address.',
          fix: "Give the image its media type: { type: 'image', url, mediaType: 'image/png' }.",
        },
      );
    }
    return {
      fileData: {
        fileUri: part.url,
        mimeType: part.mediaType,
        ...(part.type === 'file' && part.name !== undefined ? { displayName: part.name } : {}),
      },
    };
  }

  private _toolConfigOf(prompt: LlmPrompt, sdk: typeof GenaiSdk): ToolConfig {
    const { FunctionCallingConfigMode } = sdk;
    const choice = prompt.toolChoice;
    if (typeof choice !== 'string') {
      return {
        functionCallingConfig: {
          mode: FunctionCallingConfigMode.ANY,
          allowedFunctionNames: [choice.name],
        },
      };
    }
    const modes = {
      auto: FunctionCallingConfigMode.AUTO,
      none: FunctionCallingConfigMode.NONE,
      required: FunctionCallingConfigMode.ANY,
    } as const;
    return { functionCallingConfig: { mode: modes[choice] } };
  }

  /** The content of Gemini for a message: the assistant is `model`, tool results a user turn. */
  private _contentOf(message: LlmPromptMessage): Content {
    switch (message.role) {
      case 'user':
        return {
          role: 'user',
          parts: message.content.map((p): Part =>
            p.type === 'text' ? { text: p.text } : this._mediaOf(p),
          ),
        };
      case 'assistant': {
        let isFirstCall = true;
        // The thoughts stay out: Gemini checks the signatures of the calls instead.
        return {
          role: 'model',
          parts: message.content.flatMap((p): Part[] => {
            if (p.type === 'reasoning') {
              return [];
            }
            if (p.type === 'text') {
              return [{ text: p.text }];
            }
            // Only the first call of an answer carries a signature when calls run in parallel.
            const signature = p.signature ?? (isFirstCall ? SKIP_SIGNATURE : undefined);
            isFirstCall = false;
            return [
              {
                functionCall: { ...this._idOf(p.id), name: p.name, args: { ...p.input } },
                ...(signature === undefined ? {} : { thoughtSignature: signature }),
              },
            ];
          }),
        };
      }
      case 'tool':
        return {
          role: 'user',
          parts: message.content.map((r): Part => ({
            functionResponse: {
              ...this._idOf(r.id),
              name: r.name,
              response: r.isError === true ? { error: r.output } : { output: r.output },
            },
          })),
        };
    }
  }

  /** The id of a call for Gemini: none for an id the driver made. */
  private _idOf(id: string): { id?: string } {
    return id.startsWith(OWN_ID) ? {} : { id };
  }

  /**
   * Adds the parts of an answer (or of a chunk of it) to the collected content: thoughts and
   * text, each merged with the piece of its kind before it, and function calls. Gives the new
   * pieces of thoughts and text.
   */
  private _collect(response: GenerateContentResponse, collected: Collected): LlmDelta[] {
    const deltas: LlmDelta[] = [];
    const content = collected.content;
    for (const part of response.candidates?.[0]?.content?.parts ?? []) {
      const call = part.functionCall;
      if (call !== undefined) {
        const id = call.id !== undefined && call.id !== '' ? call.id : `${OWN_ID}${randomUUID()}`;
        content.push(this.toolCallOf(id, call.name ?? '', call.args, part.thoughtSignature));
      } else if (part.text !== undefined && part.text !== '') {
        const type = part.thought === true ? 'reasoning' : 'text';
        deltas.push({ type, text: part.text });
        const lastPart = content.at(-1);
        if (lastPart?.type === type) {
          content[content.length - 1] = { type, text: lastPart.text + part.text };
        } else {
          content.push({ type, text: part.text });
        }
      }
    }
    return deltas;
  }

  /** What an answer, or a chunk of it after the ones before, says about why it stopped. */
  private _stateOf(
    response: GenerateContentResponse,
    before: FinishState | undefined,
  ): FinishState {
    const candidate = response.candidates?.[0];
    const reason = candidate?.finishReason ?? before?.reason;
    return {
      hasCandidate: candidate !== undefined || before?.hasCandidate === true,
      isBlocked: response.promptFeedback?.blockReason !== undefined || before?.isBlocked === true,
      ...(reason === undefined ? {} : { reason }),
    };
  }

  private _finishOf(state: FinishState, collected: Collected): LlmFinish {
    if (!state.hasCandidate) {
      return state.isBlocked ? 'content-filter' : 'other';
    }
    const reason = state.reason ?? 'STOP';
    if (reason === 'STOP') {
      return collected.content.some((p) => p.type === 'tool-call') ? 'tool-calls' : 'stop';
    }
    return FINISHES[reason] ?? 'other';
  }

  private _usageOf(response: GenerateContentResponse): LlmReply['usage'] {
    const usage = response.usageMetadata;
    return {
      inputTokens: usage?.promptTokenCount ?? 0,
      outputTokens: (usage?.candidatesTokenCount ?? 0) + (usage?.thoughtsTokenCount ?? 0),
      cachedInputTokens: usage?.cachedContentTokenCount ?? 0,
      reasoningTokens: usage?.thoughtsTokenCount ?? 0,
    };
  }
}
