import { describe, expect, it } from 'vitest';
import {
  LlmAuthenticationError,
  LlmCancelledError,
  LlmFinishItems,
  LlmOutputError,
  LlmProviderError,
  LlmQuotaError,
  LlmReasoningEffortItems,
  LlmRequestError,
  LlmRoleItems,
  LlmStepLimitError,
  LlmToolModeItems,
  LlmTimeoutError,
  LlmUnavailableError,
} from '@leyyo/llm';
import en from '../src/assets/i18n/en.json' with { type: 'json' };

// Every exported literal and error class has its en texts (the leyyo `txt` rule).
const texts = en as Record<string, Record<string, string> | undefined>;

/** The keys of the texts of a root key, sorted. */
function keysOf(key: string): string[] {
  return Object.keys(texts[key] ?? {}).sort();
}

describe('[2.1] en texts', () => {
  it('[2.1.1] every error class has a text', () => {
    const classes = [
      LlmAuthenticationError,
      LlmCancelledError,
      LlmOutputError,
      LlmProviderError,
      LlmQuotaError,
      LlmRequestError,
      LlmStepLimitError,
      LlmTimeoutError,
      LlmUnavailableError,
    ];
    expect(keysOf('leyyo.llm.error')).toEqual(classes.map((c) => c.name).sort());
  });

  it('[2.1.2] every value of every literal has a text', () => {
    expect(keysOf('leyyo.llm.LlmRole')).toEqual([...LlmRoleItems].sort());
    expect(keysOf('leyyo.llm.LlmFinish')).toEqual([...LlmFinishItems].sort());
    expect(keysOf('leyyo.llm.LlmToolMode')).toEqual([...LlmToolModeItems].sort());
    expect(keysOf('leyyo.llm.LlmReasoningEffort')).toEqual([...LlmReasoningEffortItems].sort());
  });
});
