import {
  connections,
  healthChecks,
  Injectable,
  type Connection,
  type ConnectionSpec,
  logger,
  OnBootstrap,
  OnShutdown,
  OnReady,
  OnVerify,
  type HookCall,
} from '@leyyo/core';
import type { LlmBase } from './base.ts';
import { LlmUnavailableError } from './llm-unavailable.error.ts';
import { llms } from './pool.ts';
import { FQN } from './leyyo/namespace.ts';

const log = logger.named(FQN.of('LlmHost'));
/** The watch of the pool (`@leyyo/core`): tells of a late attach and keeps the work it began. */
const watch = llms.$leyyo.watch;

// The pool with the methods the package uses itself.

/**
 * Puts the LLM connections into the lifecycle: an eager one (`.configure({ eager: true })`,
 * `LLM_<DRIVER>_EAGER`, `LLM_EAGER`) opens at bootstrap, any other on its first call; all close at
 * shutdown. Every connection gets a non-critical health check, `llm-<name>`, in `healthChecks` of
 * `@leyyo/core` (`UP` and idle until the connection opens), and `llmMetrics` measures the
 * operations through `metricFactory`; both report once the application plugs in its infra
 * package. A connection attached after `connect` ran (inside a bootstrap hook that runs after it,
 * or while the application runs) joins the same way as it is attached. Joins the application when
 * the package is imported; never call it yourself.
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
    // From here on a connection joins as it is attached (record-39).
    watch.begin();
    watch.watch(this._startLate);
    // Read and checked at start, also for a connection that opens later.
    list.forEach((d) => d.$leyyo.options());
    const specs = list.map((d) => this._specOf(d));
    specs.forEach((s) => connections.register(s));
    await connections.startAll(specs);
    this._registerChecks();
  }

  /**
   * Waits for the connections attached after `connect` (inside a bootstrap or a ready hook): the
   * config of each was read as it was attached, and an eager one opens then. A wrong config or an
   * eager required connection that cannot open stops the start here, as in `connect`. Runs at
   * `ready` and again at `verify`, after every ready hook; one attached later still opens on its
   * first call (an eager one at once, its failure logged as an error).
   * @throws {ConfigLoadError} and the errors of an eager connection's open.
   */
  @OnReady()
  @OnVerify()
  async connectLate(call?: HookCall): Promise<void> {
    // The start ends at `verify` (and on a direct call): a late one logs its failure from then on.
    await watch.settle(call?.stage !== 'ready');
  }

  /**
   * Brings a connection attached after `connect` into the lifecycle: known to `connections` at
   * once, so its first call opens it; its config read and an eager one opened in the background,
   * waited for by `connectLate` during the start and logged as an error after it. A field, so the
   * same function is watched once however often `connect` runs.
   */
  private readonly _startLate = (llm: LlmBase): void => {
    const spec = this._specOf(llm, false);
    connections.register(spec);
    this._registerChecks([llm]);
    const starting = Promise.resolve().then(() => {
      llm.$leyyo.options();
      return connections.start(this._specOf(llm));
    });
    watch.late(starting, (e) => {
      log.error('an llm connection attached after the start failed', e, {
        llm: llm.name,
        driver: llm.tech,
      });
    });
  };

  /** Closes every connection; one that fails to close does not keep the others open. */
  @OnShutdown()
  async close(): Promise<void> {
    watch.unwatch();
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
  private _specOf(llm: LlmBase, isEager = llm.$leyyo.isEager()): ConnectionSpec {
    return {
      area: 'llm',
      name: llm.name,
      open: (signal?: AbortSignal) => llm.connect(signal),
      probe: () => connections.probe(llm),
      unavailable: () => new LlmUnavailableError({ llm: llm.name, op: 'down' }),
      direction: llm.direction,
      isEager,
    };
  }

  /** A check per connection in `healthChecks` of `@leyyo/core`, once per process. */
  private _registerChecks(list: readonly LlmBase[] = llms.list()): void {
    for (const connection of list) {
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
