import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LlmQwen } from '@leyyo/llm-qwen';

describe('transport policy (common-1660)', () => {
  test('[llm-t298] an http:// baseUrl off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'qwen',
      attach: (name, address, insecure) =>
        LlmQwen.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
