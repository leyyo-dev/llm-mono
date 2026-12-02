import { describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { testTool } from '@leyyo/core/testing';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LlmAnthropic } from '@leyyo/llm-anthropic';

describe('transport policy (common-1660)', () => {
  test('[llm-t293] an http:// baseUrl off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'anthropic',
      attach: (name, address, insecure) =>
        LlmAnthropic.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });

  test('[llm-t301] an http:// baseURL of .native(...) off loopback is refused at attach too', () => {
    assert.equal(
      testTool.codeOf(() =>
        LlmAnthropic.create('native-plain')
          .configure({ apiKey: 'k' })
          .native({ baseURL: 'http://api.vendor.example' })
          .attach(),
      ),
      'leyyo.core.transport.refused',
    );
  });
});
