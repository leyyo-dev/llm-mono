import { DeveloperError } from '@leyyo/core';
import { LLM_DEFAULT_NAME, llms, type LlmBase } from '@leyyo/llm';
/** What the models of the package share: finding the Leyyo LLM and refusing what it cannot take. */
export interface AiSdkShared {
  /** The Leyyo LLM: by its name in the pool (`llms`), itself, or `main` when not given. */
  llmOf(llm: string | LlmBase | undefined): LlmBase;
  /**
   * The error of a feature of the AI SDK the Leyyo LLM has no place for; it is refused, never
   * dropped, so a call never runs without something its caller asked for.
   */
  unsupported(feature: string, fix: string): DeveloperError;
}

class AiSdkSharedImpl implements AiSdkShared {
  llmOf(llm: string | LlmBase | undefined): LlmBase {
    return typeof llm === 'object' ? llm : llms.get(llm ?? LLM_DEFAULT_NAME);
  }

  unsupported(feature: string, fix: string): DeveloperError {
    return new DeveloperError(
      'leyyo.llm.ai-sdk.unsupported',
      `A Leyyo LLM cannot take ${feature} of the AI SDK`,
      {
        feature,
        hint: `@leyyo/llm-ai-sdk maps the AI SDK onto the request of @leyyo/llm (text, images, files, reasoning, tools, tool choice, JSON output, stop texts, maxTokens, temperature, topP), and ${feature} has no field there.`,
        fix,
      },
    );
  }
}

/** The shared helpers of the package; not exported from it. */
export const aiSdkShared: AiSdkShared = new AiSdkSharedImpl();
