import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, connections, testResets } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { LlmHost, llms } from '@leyyo/llm';

/** Whether the AWS SDK module was loaded, and how many clients it made. */
const library = vi.hoisted(() => ({ isLoaded: false, clients: 0 }));

// A stand-in of the Bedrock runtime client that tells when it is loaded; no AWS account is needed.
vi.mock('@aws-sdk/client-bedrock-runtime', () => {
  library.isLoaded = true;
  class BedrockRuntimeClient {
    constructor() {
      library.clients += 1;
    }
    destroy(): void {
      // Nothing to close.
    }
  }
  return { BedrockRuntimeClient };
});

afterEach(async () => {
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  await testResets.$testRun();
});

describe('a Bedrock connection opened on its first use', () => {
  test('[llm-t280] the main entry loads no AWS SDK, the connection loads it when it opens; LLM_EAGER opens it at start; the SDK comes from /sdk', async () => {
    const driver = await import('@leyyo/llm-bedrock');
    assert.equal('bedrock' in driver, false);
    assert.equal(library.isLoaded, false);
    const keys = {
      LLM_BEDROCK_REGION: 'eu-central-1',
      LLM_BEDROCK_ACCESS_KEY_ID: 'AKIDEXAMPLE',
      LLM_BEDROCK_SECRET_ACCESS_KEY: 'secret',
    };
    config.load({ sources: [testTool.source(keys)] });
    const lazy = driver.LlmBedrock.create().configure(driver.LLM_BEDROCK_CONFIG).attach();
    const host = new LlmHost();
    await host.connect();
    assert.equal(library.isLoaded, false);
    assert.equal(lazy.isConnected, false);
    await lazy.connect();
    assert.equal(library.isLoaded, true);
    assert.equal(library.clients, 1);
    await host.close();
    connections.$testReset();
    llms.$testReset();
    config.$testReset();
    config.load({ sources: [testTool.source({ ...keys, LLM_EAGER: 'true' })] });
    const eager = driver.LlmBedrock.create().configure(driver.LLM_BEDROCK_CONFIG).attach();
    const again = new LlmHost();
    await again.connect();
    assert.equal(eager.isConnected, true);
    assert.equal(library.clients, 2);
    await again.close();
    const sdk = await import('@leyyo/llm-bedrock/sdk');
    assert.equal(typeof sdk.bedrock.BedrockRuntimeClient, 'function');
  });
});
