import { Config, Field, Sealed, Secret } from '@leyyo/core';
import { LlmConfig } from '@leyyo/llm';
import type { LlmOpenaiOptions } from '@leyyo/llm-openai';
import type { QwenRegion } from '../qwen-region.ts';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmQwenConfig`, its token in `.configure(...)`. */
export const LLM_QWEN_CONFIG = FQN.of('LlmQwenConfig');

/** The options of a Qwen connection: those of OpenAI's protocol, and the region. */
export interface LlmQwenOptions extends Omit<LlmOpenaiOptions, 'preset'> {
  /** The region of the API key; `international` (Singapore) by default. A `baseUrl` wins over it. */
  readonly region?: QwenRegion | undefined;
}

/**
 * The config of a Qwen connection, `LLM_QWEN_*` (`_API_KEY`, `_REGION`, `_BASE_URL`, `_MODEL`,
 * `_EMBEDDING_MODEL`, `_MAX_TOKENS`, `_TIMEOUT_MS`, `_STREAM_IDLE_TIMEOUT_MS`, `_PING_TIMEOUT_MS`,
 * `_MAX_RETRIES`), read only when a connection uses it (`.configure(LLM_QWEN_CONFIG)`). Qwen only
 * speaks OpenAI's protocol, so its config is its own, never a fork of `LlmOpenaiConfig`, with no
 * fallback to `LLM_OPENAI_*` and none of the OpenAI library's keys (`dsr.5.7`).
 */
@Config(LLM_QWEN_CONFIG, { prefix: 'LLM_QWEN', onDemand: true })
export class LlmQwenConfig extends LlmConfig implements LlmQwenOptions {
  /** `LLM_QWEN_API_KEY`: the DashScope API key. */
  @Field('leyyo.core.PlainText | undefined')
  @Secret()
  @Sealed()
  apiKey: string | undefined;
  /** `LLM_QWEN_REGION`: `international` or `china`. */
  @Field('leyyo.llm.qwen.QwenRegion | undefined')
  @Sealed()
  region: QwenRegion | undefined;
  /** `LLM_QWEN_BASE_URL`: another address of the compatible API; it wins over the region. */
  @Field('leyyo.core.PlainText | undefined')
  @Sealed()
  baseUrl: string | undefined;
}
