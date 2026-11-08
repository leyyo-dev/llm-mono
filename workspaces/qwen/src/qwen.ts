import type { HookSet } from '@leyyo/core';
import type { LlmHook, LlmPrompt, LlmSettings } from '@leyyo/llm';
import { LlmOpenai, LlmOpenaiSetup, type openai } from '@leyyo/llm-openai';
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
 * system prompt, and an embedding request takes at most 10 texts. Qwen models served by Ollama or
 * vLLM go through `@leyyo/llm-ollama` or `@leyyo/llm-openai`.
 */
export class LlmQwen extends LlmOpenai<LlmQwenOptions> {
  protected override readonly maxEmbedInputs: number = 10;

  /** The setup of a Qwen model. */
  static override create(name?: string): LlmQwenSetup {
    return new LlmQwenSetup(
      name,
      (settings, n, library, hooks) => new LlmQwen(n, settings, library, hooks),
      LlmQwenConfig,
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

  /** The address of the region, when neither the options nor `.native(...)` give one. */
  protected override defaultsOf(): Partial<openai.ClientOptions> {
    const region = this.resolved().region ?? 'international';
    return { ...super.defaultsOf(), baseURL: BASE_URLS[region] };
  }

  protected override tokenLimitOf(maxTokens: number): Record<string, number> {
    return { max_tokens: maxTokens };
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
