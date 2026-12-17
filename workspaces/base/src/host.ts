import {
  connections,
  healthChecks,
  Injectable,
  type Connection,
  type ConnectionSpec,
  logger,
  OnBootstrap,
  OnShutdown,
} from '@leyyo/core';
import type { LlmBase } from './base.ts';
import { LlmUnavailableError } from './llm-unavailable.error.ts';
import { llms } from './pool.ts';

const log = logger.named('leyyo.llm.LlmHost');

// The pool with the methods the package uses itself.

/**
 * Puts the LLM connections into the lifecycle: an eager one (`.configure({ eager: true })`,
 * `LLM_<DRIVER>_EAGER`, `LLM_EAGER`) opens at bootstrap, any other on its first call; all close at
 * shutdown. Every connection gets a non-critical health check, `llm-<name>`, in `healthChecks` of
 * `@leyyo/core` (`UP` and idle until the connection opens), and `llmMetrics` measures the
 * operations through `metricFactory`; both report once the application plugs in its infra
 * package. Joins the application when the package is imported; never call it yourself.
 */
@Injectable()
export class LlmHost {
  /**
   * Attaches the setups left without `.attach()`, reads the config of every connection (a wrong
   * config stops the start, opened or not), then opens the eager ones; any other opens on its first
   * call (its driver loads its library then). A required connection that fails to open stops the
   * start, an optional one (`.optional()`) is tried again in the background.
   */
  @OnBootstrap()
  async connect(): Promise<void> {
    llms.$leyyo.verify();
    const list = llms.list();
    // Read and checked at start, also for a connection that opens later.
    list.forEach((d) => d.$leyyo.options());
    const specs = list.map((d) => this._specOf(d));
    specs.forEach((s) => connections.register(s));
    await connections.startAll(specs);
    this._registerChecks();
  }

  /** Closes every connection; one that fails to close does not keep the others open. */
  @OnShutdown()
  async close(): Promise<void> {
    connections.stop('llm');
    // A close builds nothing: a setup left without .attach() was never started.
    await Promise.all(
      llms.$leyyo.attached().map((d) =>
        d.close().catch((e: unknown) => {
          log.warn('an llm connection could not be closed', e, { llm: d.name });
        }),
      ),
    );
  }

  /** How `connections` opens a connection, and when (its direction, whether it is eager). */
  private _specOf(llm: LlmBase): ConnectionSpec {
    return {
      area: 'llm',
      name: llm.name,
      open: () => llm.connect(),
      probe: () => connections.probe(llm),
      unavailable: () => new LlmUnavailableError({ llm: llm.name, op: 'down' }),
      direction: llm.direction,
      isEager: llm.$leyyo.isEager(),
    };
  }

  /** A check per connection in `healthChecks` of `@leyyo/core`, once per process. */
  private _registerChecks(): void {
    for (const connection of llms.list()) {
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
