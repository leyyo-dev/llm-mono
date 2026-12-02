import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LlmBedrock } from '@leyyo/llm-bedrock';

describe('transport policy (common-1660)', () => {
  test('[llm-t300] an http:// endpoint off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'bedrock',
      attach: (name, address, insecure) =>
        LlmBedrock.create(name)
          .configure({ region: 'eu-central-1', endpoint: address, insecure })
          .attach(),
    });
    assert.equal(accepted.length, 1);
  });
});
