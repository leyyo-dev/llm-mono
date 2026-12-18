import { metricFactory, testResets, type MetricCounter, type MetricHistogram } from '@leyyo/core';

/** An operation of an LLM model that is measured; `run` is measured as the chats it makes. */
export type LlmOperation = 'connect' | 'ping' | 'chat' | 'stream' | 'embed' | 'rerank';

/** How an operation ended. */
export type OperationResult = 'ok' | 'error';

/** Which tokens are counted: those of the prompt (`input`) or of the answer (`output`). */
export type TokenKind = 'input' | 'output';

/**
 * The Prometheus metrics of the LLM models, created through `metricFactory` of `@leyyo/core` at
 * their first use. Nothing is measured until the application plugs a metrics package into the
 * core.
 */
export interface LlmMetrics {
  /** Counts an operation by how it ended and records how long it took. */
  measured(connection: string, op: LlmOperation, result: OperationResult, seconds: number): void;
  /** Counts the tokens a call used, by the model that answered. */
  counted(connection: string, model: string, kind: TokenKind, tokens: number): void;
  /** Counts what a call of a priced model cost, by the model that answered. */
  costed(connection: string, model: string, cost: number): void;
  /** Only for tests: forgets the metrics; they are created again at their first use. */
  $testReset(): void;
}

/** The metrics, once created. */
interface LlmMetricSet {
  readonly operations: MetricCounter;
  readonly duration: MetricHistogram;
  readonly tokens: MetricCounter;
  readonly cost: MetricCounter;
}

class LlmMetricsImpl implements LlmMetrics {
  private _metrics: LlmMetricSet | undefined;

  measured(connection: string, op: LlmOperation, result: OperationResult, seconds: number): void {
    const metrics = this._create();
    metrics.operations.inc({ connection, op, result });
    metrics.duration.observe({ connection, op }, seconds);
  }

  counted(connection: string, model: string, kind: TokenKind, tokens: number): void {
    if (tokens > 0) {
      this._create().tokens.inc({ connection, model, kind }, tokens);
    }
  }

  costed(connection: string, model: string, cost: number): void {
    if (cost > 0) {
      this._create().cost.inc({ connection, model }, cost);
    }
  }

  $testReset(): void {
    this._metrics = undefined;
  }

  /** Creates the metrics in `metricFactory` once. */
  private _create(): LlmMetricSet {
    this._metrics ??= {
      operations: metricFactory.createCounter({
        name: 'llm_operations_total',
        help: 'Operations of an LLM model, by how they ended',
        labelNames: ['connection', 'op', 'result'],
      }),
      duration: metricFactory.createHistogram({
        name: 'llm_operation_duration_seconds',
        help: 'How long an operation of an LLM model took',
        labelNames: ['connection', 'op'],
      }),
      tokens: metricFactory.createCounter({
        name: 'llm_tokens_total',
        help: 'Tokens used by the calls of an LLM model, by the model that answered',
        labelNames: ['connection', 'model', 'kind'],
      }),
      cost: metricFactory.createCounter({
        name: 'llm_cost_total',
        help: 'What the calls of an LLM model cost by the prices of its options, by the model that answered',
        labelNames: ['connection', 'model'],
      }),
    };
    return this._metrics;
  }
}

/** The metrics of the LLM models of the process. */
export const llmMetrics: LlmMetrics = new LlmMetricsImpl();

// Back to the start in a test: testResets.$testRun() of @leyyo/core.
testResets.register('leyyo.llm.metrics', () => {
  llmMetrics.$testReset();
});
