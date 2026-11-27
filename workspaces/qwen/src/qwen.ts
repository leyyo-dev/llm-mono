import { DeveloperError, type HookSet } from '@leyyo/core';
import type { LlmAudioPart, LlmHook, LlmPrompt, LlmReasoning, LlmSettings } from '@leyyo/llm';
import { LlmOpenai, LlmOpenaiSetup } from '@leyyo/llm-openai';
import type { openai } from '@leyyo/llm-openai/sdk';
import { LlmQwenConfig, type LlmQwenOptions } from './config/qwen.config.ts';
import type { QwenRegion } from './qwen-region.ts';

/** The OpenAI-compatible addresses of Model Studio, by region. */
const BASE_URLS: Readonly<Record<QwenRegion, string>> = {
  international: 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
  china: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
};

/**
 * The setup of `LlmQwen`: `.configure(...)`, `.native(...)` with the options of the `OpenAI` client
 * (`maxRetries`, `fetch`, ...; the API key and the address of the options win), `.attach()`.
 */
export class LlmQwenSetup extends LlmOpenaiSetup<LlmQwen, LlmQwenOptions> {}

/**
 * A Qwen model of Alibaba Cloud Model Studio (DashScope), through its OpenAI-compatible API:
 * `LlmQwen.create().configure(LLM_QWEN_CONFIG).attach()` reads `LLM_QWEN_*`,
 * `.configure({ apiKey, model: 'qwen-plus', embeddingModel: 'text-embedding-v4' })` takes the
 * options. It is the OpenAI driver with these differences: the limit of the answer is
 * `max_tokens`, structured output is a `json_object` response format with the schema in the
 * system prompt, an embedding request takes at most 10 texts, it runs on the Chat Completions API
 * only (no `api: 'responses'`, no built-in tools), it takes no files, recordings (wav, mp3; the
 * Qwen-Omni models) go as `input_audio` inline as a data URL or by their address, and `reasoning`
 * is DashScope's thinking: `enable_thinking` with a `thinking_budget` (the budget of the effort, or
 * `budgetTokens`); the thinking comes back as `reasoning_content`. Some models think only in a
 * stream. Qwen models served by Ollama or vLLM go through `@leyyo/llm-ollama` or
 * `@leyyo/llm-openai`.
 */
export class LlmQwen extends LlmOpenai<LlmQwenOptions> {
  protected override readonly maxEmbedInputs: number = 10;

  /** @inheritDoc */
  override get fileTypes(): readonly string[] {
    return [];
  }

  /** @inheritDoc */
  override get hasFileUrls(): boolean {
    return false;
  }

  /** @inheritDoc */
  override get hasAudioUrls(): boolean {
    return true;
  }

  /** @inheritDoc */
  override get hasReasoningBudget(): boolean {
    return true;
  }

  /** The setup of a Qwen model. */
  static override create(name?: string): LlmQwenSetup {
    return new LlmQwenSetup(
      name,
      (settings, n, library, hooks) => new LlmQwen(n, settings, library, hooks),
      LlmQwenConfig,
      'LlmQwen',
    );
  }

  protected constructor(
    name: string,
    settings: LlmSettings<LlmQwenOptions, LlmQwenOptions>,
    library: openai.ClientOptions | undefined,
    hooks?: HookSet<LlmHook>,
  ) {
    super('qwen', name, settings, library, hooks);
  }

  /**
   * @throws {DeveloperError} `leyyo.llm.qwen.no-responses` for the Responses API or a built-in
   * tool.
   */
  protected override open(): Promise<openai.OpenAI> {
    const { api, webSearch, fileSearchStores, computerUse } = this.resolved();
    if (
      api === 'responses' ||
      webSearch === true ||
      (fileSearchStores ?? []).length > 0 ||
      computerUse !== undefined
    ) {
      throw new DeveloperError(
        'leyyo.llm.qwen.no-responses',
        'Qwen runs on Chat Completions only',
        {
          llm: this.name,
          hint: "The Qwen driver speaks DashScope's OpenAI-compatible Chat Completions API; OpenAI's Responses API and its built-in tools are not there.",
          fix: 'Leave api, webSearch, fileSearchStores and computerUse out of the options of a Qwen connection.',
        },
      );
    }
    return super.open();
  }

  /** The address of the region, when neither the options nor `.native(...)` give one. */
  protected override defaultsOf(): Partial<openai.ClientOptions> {
    const region = this.resolved().region ?? 'international';
    return { ...super.defaultsOf(), baseURL: BASE_URLS[region] };
  }

  /** DashScope takes the audio by its address, or inline as a data URL. */
  protected override inputAudioOf(audio: LlmAudioPart): { data: string; format: 'wav' | 'mp3' } {
    const { format } = super.inputAudioOf(audio);
    return { data: audio.url ?? `data:;base64,${audio.data}`, format };
  }

  protected override tokenLimitOf(maxTokens: number): Record<string, number> {
    return { max_tokens: maxTokens };
  }

  protected override reasoningOf(reasoning: LlmReasoning): Record<string, unknown> {
    return { enable_thinking: true, thinking_budget: this.budgetOf(reasoning) };
  }

  protected override outputOf(): Record<string, unknown> {
    return { response_format: { type: 'json_object' } };
  }

  protected override paramsOf(prompt: LlmPrompt): ReturnType<LlmOpenai['paramsOf']> {
    if (prompt.output === undefined) {
      return super.paramsOf(prompt);
    }
    const schema = JSON.stringify(prompt.output.schema);
    const instruction = `Answer only with a JSON object of this JSON Schema: ${schema}`;
    const system = prompt.system === undefined ? instruction : `${prompt.system}\n\n${instruction}`;
    return super.paramsOf({ ...prompt, system });
  }
}
