import { describe, test } from 'vitest';
import { testMatch } from '@leyyo/core/testing';
import {
  LlmAuthenticationError,
  LlmCancelledError,
  LlmFinishItems,
  LlmHttpStatusError,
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

describe('en texts', () => {
  test('[llm-t155] every error class has a text', () => {
    const classes = [
      LlmAuthenticationError,
      LlmCancelledError,
      LlmHttpStatusError,
      LlmOutputError,
      LlmProviderError,
      LlmQuotaError,
      LlmRequestError,
      LlmStepLimitError,
      LlmTimeoutError,
      LlmUnavailableError,
    ];
    testMatch.same(keysOf('leyyo.llm.error'), classes.map((c) => c.name).sort());
  });

  test('[llm-t156] every value of every literal has a text', () => {
    testMatch.same(keysOf('leyyo.llm.LlmRole'), [...LlmRoleItems].sort());
    testMatch.same(keysOf('leyyo.llm.LlmFinish'), [...LlmFinishItems].sort());
    testMatch.same(keysOf('leyyo.llm.LlmToolMode'), [...LlmToolModeItems].sort());
    testMatch.same(keysOf('leyyo.llm.LlmReasoningEffort'), [...LlmReasoningEffortItems].sort());
  });
});
