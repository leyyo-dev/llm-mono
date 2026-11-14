import { connections } from '@leyyo/core';
import '@leyyo/app-infra';
import { health, metrics, MetricsService } from '@leyyo/app-infra';
import { LlmHost, llmMetrics, llms, LlmUnavailableError, InjectLlm } from '@leyyo/llm';
import { dataSourceContractSuite } from '@leyyo/test/vitest';
import { FakeLlm, fakeLibraryError } from './fake.ts';

// The contract of a data source area (the leyyo `dsr` rule), through the fake driver.
dataSourceContractSuite(9, {
  area: 'llm',
  tech: 'fake',
  pool: llms,
  setup: (name) => FakeLlm.create(name).configure({ model: 'fake-1' }),
  bare: (name) => FakeLlm.create(name),
  host: () => new LlmHost(),
  operate: (llm) => llm.chat({ messages: [{ role: 'user', content: 'Hello' }] }),
  unavailable: LlmUnavailableError,
  failOpen: (llm, isFailing) => {
    (llm as FakeLlm).failOpen = isFailing ? fakeLibraryError('unavailable', 'refused') : undefined;
  },
  health,
  inject: (name) => InjectLlm(name),
  metrics: {
    service: () => new MetricsService(),
    attach: (service) => {
      llmMetrics.attach(service);
    },
    render: (service) => service.render(),
  },
  reset: () => {
    connections.$testReset();
    health.$testReset();
    // The host attaches the metrics to the service of the process; forget them on both sides.
    metrics.registry.clear();
    llmMetrics.$testReset();
  },
});
