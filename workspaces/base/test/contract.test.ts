import { connections } from '@leyyo/core';
import { LlmHost, llmMetrics, llms, LlmUnavailableError, InjectLlm } from '@leyyo/llm';
import { dataSourceContractSuite } from '@leyyo/test/vitest';
import { FakeLlm, fakeLibraryError } from './fake.ts';

// The contract of a data source area (the leyyo `dsr` rule), through the fake driver.
dataSourceContractSuite(9, {
  area: 'llm',
  tech: 'fake',
  pool: llms,
  // The contract opens every connection at bootstrap: eager; `lazy` tests the open on the first
  // call (dsr.3.8), llm-t277 and the tests after it what is the area's own.
  setup: (name) => FakeLlm.create(name).configure({ model: 'fake-1', eager: true }),
  bare: (name) => FakeLlm.create(name),
  host: () => new LlmHost(),
  operate: (llm) => llm.chat({ messages: [{ role: 'user', content: 'Hello' }] }),
  unavailable: LlmUnavailableError,
  failOpen: (llm, isFailing) => {
    (llm as FakeLlm).failOpen = isFailing ? fakeLibraryError('unavailable', 'refused') : undefined;
  },
  drop: (llm, isDropped) => {
    (llm as FakeLlm).isDropped = isDropped;
  },
  inject: (name) => InjectLlm(name),
  // Health checks and metrics through the core contracts, read from testTool.infra().
  infra: true,
  lazy: {
    setup: (name) => FakeLlm.create(name).configure({ model: 'fake-1' }),
    native: (llm) => llm.native,
    hold: (llm) => {
      let release = (): void => undefined;
      (llm as FakeLlm).openHold = new Promise((resolve) => {
        release = resolve;
      });
      return () => {
        release();
      };
    },
  },
  reset: () => {
    connections.$testReset();
    // Forgets the metrics; they are created again at their first use.
    llmMetrics.$testReset();
  },
});
