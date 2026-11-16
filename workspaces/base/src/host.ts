import {
  connections,
  Injectable,
  type Connection,
  logger,
  OnBootstrap,
  OnShutdown,
  packageGuard,
} from '@leyyo/core';
import { LlmUnavailableError } from './llm-unavailable.error.ts';
import { llmMetrics } from './metrics.ts';
import { healthChecks, llms, type LlmPoolImpl } from './pool.ts';

const log = logger.named('leyyo.llm.LlmHost');

// The pool with the methods the package uses itself.
const modelPool = llms as LlmPoolImpl;

/**
 * Puts the LLM connections into the lifecycle: they open at bootstrap and close at shutdown.
 * When the application has imported `@leyyo/app-infra`, every connection gets a non-critical
 * health check, `llm-<name>`, and `llmMetrics` measures the operations. Joins the
 * application when the package is imported; never call it yourself.
 */
@Injectable()
export class LlmHost {
  /**
   * Attaches the setups left without `.attach()`, then opens every connection; a required one that
   * fails stops the start, an optional one (`.optional()`) is tried again in the background.
   */
  @OnBootstrap()
  async connect(): Promise<void> {
    modelPool.verify();
    await Promise.all(
      modelPool.list().map((d) =>
        connections.open({
          area: 'llm',
          name: d.name,
          open: () => d.connect(),
          probe: () => (d.isConnected ? d.ping() : d.connect()),
          unavailable: () => new LlmUnavailableError({ llm: d.name, op: 'down' }),
        }),
      ),
    );
    await this._attachInfra();
  }

  /** Closes every connection; one that fails to close does not keep the others open. */
  @OnShutdown()
  async close(): Promise<void> {
    connections.stop('llm');
    await Promise.all(
      modelPool.list().map((d) =>
        d.close().catch((e: unknown) => {
          log.warn('an llm connection could not be closed', e, { llm: d.name });
        }),
      ),
    );
  }

  /**
   * A check per connection and the metrics of `llmMetrics`, when the application has imported
   * `@leyyo/app-infra`; it is never loaded from here, so an application without it gets no infra
   * endpoints.
   */
  private async _attachInfra(): Promise<void> {
    if (!packageGuard.has('@leyyo/app-infra')) {
      return;
    }
    const infra = await import('@leyyo/app-infra');
    llmMetrics.attach(infra.metrics);
    for (const connection of modelPool.list()) {
      const name = `llm-${connection.name}`;
      if (!healthChecks.has(name)) {
        infra.health.register({
          name,
          critical: false,
          ...this._connectionOf(connection.name),
          check: () => connection.ping(),
        });
        healthChecks.add(name);
      }
    }
  }

  /** The state of a connection for its health check, once it was opened. */
  private _connectionOf(name: string): { connection?: Connection } {
    const connection = connections.find('llm', name);
    return connection === undefined ? {} : { connection };
  }
}
