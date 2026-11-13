import { testResets } from '@leyyo/core';

/** A counter of `@leyyo/app-infra`, as far as the LLM base uses it. */
interface MetricCounter {
  inc(labels: Readonly<Record<string, string>>, value?: number): void;
}

/** A histogram of `@leyyo/app-infra`, as far as the LLM base uses it. */
interface MetricHistogram {
  observe(labels: Readonly<Record<string, string>>, value: number): void;
}

/** The part of `metrics` of `@leyyo/app-infra` the LLM base needs. */
export interface MetricFactory {
  createCounter(config: {
    name: string;
    help: string;
    labelNames: readonly string[];
  }): MetricCounter;
  createHistogram(config: {
    name: string;
    help: string;
    labelNames: readonly string[];
  }): MetricHistogram;
}

/** An operation of an LLM model that is measured; `run` is measured as the chats it makes. */
export type LlmOperation = 'connect' | 'ping' | 'chat' | 'stream' | 'embed';

/** How an operation ended. */
export type OperationResult = 'ok' | 'error';

/** Which tokens are counted: those of the prompt (`input`) or of the answer (`output`). */
export type TokenKind = 'input' | 'output';

/**
 * The Prometheus metrics of the LLM models. Nothing is measured until the host attaches them,
 * which it does only when the application has imported `@leyyo/app-infra`.
 */
export interface LlmMetrics {
  /** Creates the metrics once; later calls do nothing. */
  attach(factory: MetricFactory): void;
  /** Counts an operation by how it ended and records how long it took. */
  measured(connection: string, op: LlmOperation, result: OperationResult, seconds: number): void;
  /** Counts the tokens a call used, by the model that answered. */
  counted(connection: string, model: string, kind: TokenKind, tokens: number): void;
  /** Counts what a call of a priced model cost, by the model that answered. */
  costed(connection: string, model: string, cost: number): void;
  /** Only for tests: forgets the metrics, so another factory can be attached. */
  $testReset(): void;
}

class LlmMetricsImpl implements LlmMetrics {
  private _operations: MetricCounter | undefined;
  private _duration: MetricHistogram | undefined;
  private _tokens: MetricCounter | undefined;
  private _cost: MetricCounter | undefined;

  attach(factory: MetricFactory): void {
    if (this._operations !== undefined) {
      return;
    }
    this._operations = factory.createCounter({
      name: 'llm_operations_total',
      help: 'Operations of an LLM model, by how they ended',
      labelNames: ['connection', 'op', 'result'],
    });
    this._duration = factory.createHistogram({
      name: 'llm_operation_duration_seconds',
      help: 'How long an operation of an LLM model took',
      labelNames: ['connection', 'op'],
    });
    this._tokens = factory.createCounter({
      name: 'llm_tokens_total',
      help: 'Tokens used by the calls of an LLM model, by the model that answered',
      labelNames: ['connection', 'model', 'kind'],
    });
    this._cost = factory.createCounter({
      name: 'llm_cost_total',
      help: 'What the calls of an LLM model cost by the prices of its options, by the model that answered',
      labelNames: ['connection', 'model'],
    });
  }

  measured(connection: string, op: LlmOperation, result: OperationResult, seconds: number): void {
    this._operations?.inc({ connection, op, result });
    this._duration?.observe({ connection, op }, seconds);
  }

  counted(connection: string, model: string, kind: TokenKind, tokens: number): void {
    if (tokens > 0) {
      this._tokens?.inc({ connection, model, kind }, tokens);
    }
  }

  costed(connection: string, model: string, cost: number): void {
    if (cost > 0) {
      this._cost?.inc({ connection, model }, cost);
    }
  }

  $testReset(): void {
    this._cost = undefined;
    this._operations = undefined;
    this._duration = undefined;
    this._tokens = undefined;
  }
}

/** The metrics of the LLM models of the process. */
export const llmMetrics: LlmMetrics = new LlmMetricsImpl();

// Back to the start in a test: testResets.$testRun() of @leyyo/core.
testResets.register('leyyo.llm.metrics', () => {
  llmMetrics.$testReset();
});
