import { LlmSetup, type LlmPrompt, type LlmSetupOptions } from '@leyyo/llm';
import { OpenAiCompatibleLlmModel, openai } from '@leyyo/llm-openai';

/** Where the API of Alibaba Cloud Model Studio runs. */
export type QwenRegion = 'international' | 'china';

/** The OpenAI-compatible addresses of Model Studio, by region. */
const BASE_URLS: Readonly<Record<QwenRegion, string>> = {
  international: 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1',
  china: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
};

/** The options of `.qwen(...)`: the options of the `OpenAI` client and the region. */
export interface QwenOptions extends openai.ClientOptions {
  /**
   * The region of the API key; `international` (Singapore) by default. A `baseURL` wins over it.
   */
  readonly region?: QwenRegion;
}

/** Options a Qwen setup collects, by setup method. */
export interface QwenLlmSetupOptions extends LlmSetupOptions {
  readonly qwen?: QwenOptions;
}

/** The setup of `QwenLlmModel`: `.llm(...)`, `.qwen({ apiKey, region })`, `.attach()`. */
export class QwenLlmSetup extends LlmSetup<QwenLlmModel, QwenLlmSetupOptions> {
  /** The DashScope API key and the region; required. */
  qwen(options: QwenOptions): this {
    return this.set('qwen', options);
  }
}

/**
 * A Qwen model of Alibaba Cloud Model Studio (DashScope), through its OpenAI-compatible API:
 * `QwenLlmModel.create('chat').llm({ model: 'qwen-plus', embeddingModel: 'text-embedding-v4' })
 * .qwen({ apiKey }).attach()`. It is the OpenAI driver with these differences: the limit of the
 * answer is `max_tokens`, structured output is a `json_object` response format with the schema
 * in the system prompt, and an embedding request takes at most 10 texts. Qwen models served by
 * Ollama or vLLM go through `@leyyo/llm-ollama` or `@leyyo/llm-openai`.
 */
export class QwenLlmModel extends OpenAiCompatibleLlmModel {
  protected override readonly maxEmbedInputs: number = 10;

  /** The setup of a Qwen model. */
  static create(name?: string): QwenLlmSetup {
    return new QwenLlmSetup(
      name,
      (o, n) => {
        // attach() checks that .qwen(...) was called.
        const { region = 'international', ...client } = o.qwen ?? {};
        return new QwenLlmModel(
          'qwen',
          n,
          o.llm,
          () => new openai.OpenAI({ baseURL: BASE_URLS[region], ...client }),
        );
      },
      ['qwen'],
    );
  }

  protected override tokenLimitOf(maxTokens: number): Record<string, number> {
    return { max_tokens: maxTokens };
  }

  protected override outputOf(): Record<string, unknown> {
    return { response_format: { type: 'json_object' } };
  }

  protected override paramsOf(prompt: LlmPrompt): ReturnType<OpenAiCompatibleLlmModel['paramsOf']> {
    if (prompt.output === undefined) {
      return super.paramsOf(prompt);
    }
    const schema = JSON.stringify(prompt.output.schema);
    const instruction = `Answer only with a JSON object of this JSON Schema: ${schema}`;
    const system = prompt.system === undefined ? instruction : `${prompt.system}\n\n${instruction}`;
    return super.paramsOf({ ...prompt, system });
  }
}
