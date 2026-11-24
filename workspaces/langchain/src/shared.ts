import { DeveloperError } from '@leyyo/core';
import { LLM_DEFAULT_NAME, llms, type LlmBase } from '@leyyo/llm';
/** What the models of the package share: finding the Leyyo LLM and refusing what it cannot take. */
export interface LangChainShared {
  /** The Leyyo LLM: by its name in the pool (`llms`), itself, or `main` when not given. */
  llmOf(llm: string | LlmBase | undefined): LlmBase;
  /**
   * The error of a feature of LangChain the Leyyo LLM has no place for; it is refused, never
   * dropped, so a call never runs without something its caller asked for. `advice` is the way
   * out for the case; it goes into the message.
   */
  unsupported(feature: string, advice: string): DeveloperError;
}

class LangChainSharedImpl implements LangChainShared {
  llmOf(llm: string | LlmBase | undefined): LlmBase {
    return typeof llm === 'object' ? llm : llms.get(llm ?? LLM_DEFAULT_NAME);
  }

  unsupported(feature: string, advice: string): DeveloperError {
    return new DeveloperError(
      'leyyo.llm.langchain.unsupported',
      `A Leyyo LLM cannot take ${feature} of LangChain. ${advice}`,
      {
        feature,
        hint: `@leyyo/llm-langchain maps LangChain onto the request of @leyyo/llm (text, images, files, reasoning, tools, tool choice, JSON output, stop texts, maxTokens, temperature, topP), and ${feature} has no field there.`,
        fix: 'Leave the feature out of the call or the model options, or set what the provider needs on the Leyyo connection (its options or .native(...)); the message names the way for the case.',
      },
    );
  }
}

/** The shared helpers of the package; not exported from it. */
export const langChainShared: LangChainShared = new LangChainSharedImpl();
