import { describe, test } from 'vitest';
import { testMatch } from '@leyyo/core/testing';
import { A2aCallError, A2aOriginError, A2aTaskError } from '@leyyo/llm-a2a';
import en from '../src/assets/i18n/en.json' with { type: 'json' };

// Every exported error class has its en text (the leyyo `txt` rule).
const texts = en as Record<string, Record<string, string> | undefined>;

describe('en texts', () => {
  test('[llm-t339] every error class has a text', () => {
    testMatch.same(
      Object.keys(texts['leyyo.llm.a2a.error'] ?? {}).sort(),
      [A2aCallError, A2aOriginError, A2aTaskError].map((c) => c.name).sort(),
    );
  });
});
