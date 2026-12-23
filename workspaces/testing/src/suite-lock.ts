import { mkdir, readdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';

/** How often a waiting suite looks at the lock; a file has no event to wait on across processes. */
const POLL_MS = 100;

/** The age from which a lock without a readable holder is taken as left behind. */
const UNREADABLE_STALE_MS = 10 * 60_000;

/** The start of the name of a ticket: `wait-<pid>-<n>`. */
const TICKET = 'wait-';

/**
 * A lock of this machine that test files in different processes share, by name: the suites of a
 * server that answers one request at a time (a model on a CPU, with one slot) take it around each
 * test, so a test never spends its time waiting behind the request of another file
 * (`exclusive` of `LlmSuiteTarget`). It is a folder in the temporary folder of the system: the
 * file `lock` holds the id of the process that has it, and every waiter leaves a ticket there.
 * The oldest ticket goes first, so a file that gives the lock back and asks again at once (its
 * next test) lets the other file in between. A lock or a ticket left by a process that is gone
 * is ignored.
 */
export class LlmSuiteLock {
  private static _tickets = 0;
  private readonly _folder: string;
  private readonly _path: string;
  private _isHeld = false;

  /** The lock of a name; letters, digits, dots and dashes of it make the name of the folder. */
  constructor(name: string) {
    this._folder = join(tmpdir(), 'leyyo-llm-suite', name.replace(/[^a-z0-9.-]/gi, '_'));
    this._path = join(this._folder, 'lock');
  }

  /** Whether this object has the lock. */
  get isHeld(): boolean {
    return this._isHeld;
  }

  /**
   * Waits until the lock is free and no other process waits longer, and takes it. With a signal
   * the wait ends when it is aborted (rejecting with its reason), and nothing is taken.
   */
  async acquire(signal?: AbortSignal): Promise<void> {
    await mkdir(this._folder, { recursive: true });
    LlmSuiteLock._tickets += 1;
    const ticket = `${TICKET}${String(process.pid)}-${String(LlmSuiteLock._tickets)}`;
    await writeFile(join(this._folder, ticket), '');
    try {
      const since = (await stat(join(this._folder, ticket))).mtimeMs;
      for (;;) {
        signal?.throwIfAborted();
        if (!(await this._isBehind(ticket, since)) && (await this._take())) {
          return;
        }
        await wait(POLL_MS, undefined, signal === undefined ? {} : { signal });
      }
    } finally {
      await rm(join(this._folder, ticket), { force: true });
    }
  }

  /** Gives the lock back; does nothing without it. */
  async release(): Promise<void> {
    if (this._isHeld) {
      this._isHeld = false;
      await rm(this._path, { force: true });
    }
  }

  /** Takes the lock when it is free, or left by a process that is gone. */
  private async _take(): Promise<boolean> {
    try {
      await writeFile(this._path, String(process.pid), { flag: 'wx' });
      this._isHeld = true;
      return true;
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'EEXIST') {
        throw e;
      }
    }
    if (await this._isLeftBehind()) {
      // Moved away first: of two waiters only one rename succeeds. Taken at the next look.
      const aside = `${this._path}.${String(process.pid)}`;
      await rename(this._path, aside).then(
        () => rm(aside, { force: true }),
        () => undefined,
      );
    }
    return false;
  }

  /** Whether a living process waits longer than the ticket (the same moment: the lower name). */
  private async _isBehind(ticket: string, since: number): Promise<boolean> {
    for (const other of await readdir(this._folder)) {
      if (!other.startsWith(TICKET) || other === ticket) {
        continue;
      }
      const holder = Number(other.slice(TICKET.length).split('-')[0]);
      if (!this._isAlive(holder)) {
        await rm(join(this._folder, other), { force: true });
        continue;
      }
      const at = await stat(join(this._folder, other)).then(
        (s) => s.mtimeMs,
        () => undefined,
      );
      if (at !== undefined && (at < since || (at === since && other < ticket))) {
        return true;
      }
    }
    return false;
  }

  /** Whether the process that has the lock is gone. */
  private async _isLeftBehind(): Promise<boolean> {
    try {
      const holder = Number(await readFile(this._path, 'utf8'));
      if (Number.isInteger(holder) && holder > 0) {
        return !this._isAlive(holder);
      }
      // Being written right now, or left empty by a process that died while it wrote.
      return Date.now() - (await stat(this._path)).mtimeMs > UNREADABLE_STALE_MS;
    } catch {
      // Released meanwhile.
      return false;
    }
  }

  private _isAlive(pid: number): boolean {
    try {
      process.kill(pid, 0);
      return true;
    } catch (e) {
      // EPERM: the process is there and belongs to another user.
      return (e as NodeJS.ErrnoException).code !== 'ESRCH';
    }
  }
}
