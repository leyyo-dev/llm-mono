import { describe, onTestFinished, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { testTool } from '@leyyo/core/testing';
import { llms } from '@leyyo/llm';
import { llmTransportCheck } from '@leyyo/llm-testing';
import { LlmOllama } from '@leyyo/llm-ollama';

describe('transport policy (common-1660)', () => {
  test('[llm-t299] an http:// baseUrl off loopback is refused at attach in production, accepted with insecure; loopback and https go as they are', () => {
    const accepted = llmTransportCheck({
      kind: 'ollama',
      attach: (name, address, insecure) =>
        LlmOllama.create(name).configure({ apiKey: 'k', baseUrl: address, insecure }).attach(),
    });
    assert.equal(accepted.length, 1);
  });

  test('[llm-t302] the default address is this machine; a remote host without a scheme is plain HTTP and refused', () => {
    onTestFinished(() => {
      llms.$testReset();
    });
    LlmOllama.create('default').configure({}).attach();
    assert.equal(
      testTool.codeOf(() =>
        LlmOllama.create('remote').configure({ baseUrl: 'ollama.internal:11434' }).attach(),
      ),
      'leyyo.core.transport.refused',
    );
  });
});
