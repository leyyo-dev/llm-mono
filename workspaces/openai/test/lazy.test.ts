import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, connections, testResets } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { LlmHost, llms } from '@leyyo/llm';

/** Whether the library was loaded, and how many clients it made. */
const library = vi.hoisted(() => ({ isLoaded: false, clients: 0 }));

// A stand-in of the OpenAI library that tells when it is loaded; no server is needed.
vi.mock('openai', () => {
  library.isLoaded = true;
  class OpenAI {
    readonly number: number;
    constructor() {
      library.clients += 1;
      this.number = library.clients;
    }
  }
  return { OpenAI, default: OpenAI };
});

afterEach(async () => {
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  await testResets.$testRun();
});

describe('an OpenAI connection opened on its first use', () => {
  test('[llm-t279] the main entry loads no library, the connection loads it when it opens; LLM_OPENAI_EAGER opens it at start; the library comes from /sdk', async () => {
    const driver = await import('@leyyo/llm-openai');
    assert.equal('openai' in driver, false);
    assert.equal(library.isLoaded, false);
    config.load({ sources: [testTool.source({ LLM_OPENAI_API_KEY: 'none' })] });
    const lazy = driver.LlmOpenai.create().configure(driver.LLM_OPENAI_CONFIG).attach();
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
    config.load({
      sources: [testTool.source({ LLM_OPENAI_API_KEY: 'none', LLM_OPENAI_EAGER: 'true' })],
    });
    const eager = driver.LlmOpenai.create().configure(driver.LLM_OPENAI_CONFIG).attach();
    assert.equal(eager.$leyyo.isEager(), true);
    const again = new LlmHost();
    await again.connect();
    assert.equal(eager.isConnected, true);
    assert.equal(library.clients, 2);
    await again.close();
    const sdk = await import('@leyyo/llm-openai/sdk');
    assert.equal(typeof sdk.openai.OpenAI, 'function');
  });
});
