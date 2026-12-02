import { describe, onTestFinished, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, transportPolicy } from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { llms } from '@leyyo/llm';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LLM_OPENAI_CONFIG, LlmOpenai } from '@leyyo/llm-openai';

describe('transport policy (common-1660)', () => {
  test('[llm-t297] an http:// baseUrl off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'openai',
      attach: (name, address, insecure) =>
        LlmOpenai.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });

  test('[llm-t303] LLM_OPENAI_INSECURE_REASON gives a config its exception when it is read at start', () => {
    onTestFinished(() => {
      llms.$testReset();
      config.$testReset();
      transportPolicy.$testReset();
    });
    config.load({
      sources: [
        testTool.source({
          DEPLOY_ENV: 'production',
          LLM_OPENAI_API_KEY: 'k',
          LLM_OPENAI_BASE_URL: 'http://api.vendor.example/v1',
          LLM_OPENAI_INSECURE_REASON: 'a fake of the provider on a closed network',
        }),
      ],
    });
    LlmOpenai.create().configure(LLM_OPENAI_CONFIG).attach().$leyyo.options();
    testMatch.like(transportPolicy.exceptions(), [
      { kind: 'openai', name: 'main', reason: 'a fake of the provider on a closed network' },
    ]);
  });
});
