import { Config, Field } from '@leyyo/core';
import { FQN } from '../leyyo/namespace.ts';

/** The FQN of `LlmAreaConfig`. */
export const LLM_AREA_CONFIG = FQN.of('LlmAreaConfig');

/**
 * The settings of every LLM connection of the process, `LLM_*`: operations force the open at start
 * without code. It wins over the same key of a connection's own config (`LLM_OPENAI_EAGER`) and
 * over its `.configure(...)`. Named `LlmAreaConfig`, since `LlmConfig` holds the fields every
 * driver's config shares.
 */
@Config(LLM_AREA_CONFIG, { prefix: 'LLM' })
export class LlmAreaConfig {
  /**
   * `LLM_EAGER`: every LLM connection opens at start; when unset each connection's own `eager`
   * decides (off by default: a connection opens on its first call).
   */
  @Field('boolean | undefined')
  eager: boolean | undefined;
}
