import {
  connections,
  healthChecks,
  Injectable,
  type Connection,
  logger,
  OnBootstrap,
  OnShutdown,
} from '@leyyo/core';
import { LlmUnavailableError } from './llm-unavailable.error.ts';
import { llms, type LlmPoolImpl } from './pool.ts';

const log = logger.named('leyyo.llm.LlmHost');

// The pool with the methods the package uses itself.
const modelPool = llms as LlmPoolImpl;

/**
 * Puts the LLM connections into the lifecycle: they open at bootstrap and close at shutdown.
 * Every connection gets a non-critical health check, `llm-<name>`, in `healthChecks` of
 * `@leyyo/core`, and `llmMetrics` measures the operations through `metricFactory`; both report
 * once the application plugs in its infra package. Joins the application when the package is
 * imported; never call it yourself.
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
    this._registerChecks();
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

  /** A check per connection in `healthChecks` of `@leyyo/core`, once per process. */
  private _registerChecks(): void {
    for (const connection of modelPool.list()) {
      const name = `llm-${connection.name}`;
      if (!healthChecks.has(name)) {
        healthChecks.register({
          name,
          critical: false,
          ...this._connectionOf(connection.name),
          check: () => connection.ping(),
        });
      }
    }
  }

  /** The state of a connection for its health check, once it was opened. */
  private _connectionOf(name: string): { connection?: Connection } {
    const connection = connections.find('llm', name);
    return connection === undefined ? {} : { connection };
  }
}
