import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LlmAzureOpenai } from '@leyyo/llm-azure-openai';

describe('transport policy (common-1660)', () => {
  test('[llm-t294] an http:// baseUrl off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'azure-openai',
      attach: (name, address, insecure) =>
        LlmAzureOpenai.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
