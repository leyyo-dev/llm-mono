import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LlmGoogle } from '@leyyo/llm-google';

describe('transport policy (common-1660)', () => {
  test('[llm-t295] an http:// baseUrl off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'google',
      attach: (name, address, insecure) =>
        LlmGoogle.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
