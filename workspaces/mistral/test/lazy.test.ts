import { afterEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
import { config, connections, testResets } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import { LlmHost, llms } from '@leyyo/llm';

/** Whether the library was loaded, and how many clients it made. */
const library = vi.hoisted(() => ({ isLoaded: false, clients: 0 }));

// A stand-in of the Mistral library that tells when it is loaded; no server is needed.
vi.mock('@mistralai/mistralai', () => {
  library.isLoaded = true;
  class Mistral {
    readonly number: number;
    constructor() {
      library.clients += 1;
      this.number = library.clients;
    }
  }
  // The driver gives the client a fetcher of its own (llm-287).
  class HTTPClient {
    readonly isStandIn = true;
  }
  return { Mistral, HTTPClient, default: Mistral };
});
vi.mock('@mistralai/mistralai/models/errors', () => {
  library.isLoaded = true;
  return {};
});

afterEach(async () => {
  connections.$testReset();
  llms.$testReset();
  config.$testReset();
  await testResets.$testRun();
});

/** The keys of a connection that reads its config. */
const KEYS = { LLM_MISTRAL_API_KEY: 'none' };

describe('a Mistral connection opened on its first use', () => {
  test('[llm-t283] the main entry loads no library, the connection loads it when it opens; LLM_MISTRAL_EAGER opens it at start; the library comes from /sdk', async () => {
    const driver = await import('@leyyo/llm-mistral');
    assert.equal('mistral' in driver, false);
    assert.equal(library.isLoaded, false);
    config.load({ sources: [testTool.source(KEYS)] });
    const lazy = driver.LlmMistral.create().configure(driver.LLM_MISTRAL_CONFIG).attach();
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
    config.load({ sources: [testTool.source({ ...KEYS, LLM_MISTRAL_EAGER: 'true' })] });
    const eager = driver.LlmMistral.create().configure(driver.LLM_MISTRAL_CONFIG).attach();
    assert.equal(eager.$leyyo.isEager(), true);
    const again = new LlmHost();
    await again.connect();
    assert.equal(eager.isConnected, true);
    assert.equal(library.clients, 2);
    await again.close();
    const sdk = await import('@leyyo/llm-mistral/sdk');
    assert.equal(typeof sdk.mistral.Mistral, 'function');
  });
});
