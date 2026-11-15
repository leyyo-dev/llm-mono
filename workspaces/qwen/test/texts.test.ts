import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { QwenRegionItems } from '@leyyo/llm-qwen';
import en from '../src/assets/i18n/en.json' with { type: 'json' };

// Every exported literal value has an en text (the leyyo `txt` rule); the package has no error
// classes of its own.
const texts = en as Record<string, Record<string, string> | undefined>;

describe('[4.1] en texts', () => {
  test('[4.1.1] every value of QwenRegion has a text', () => {
    const values = texts['leyyo.llm.qwen.QwenRegion'] ?? {};
    for (const value of QwenRegionItems) {
      assert.equal(typeof values[value], 'string', value);
    }
  });
});
