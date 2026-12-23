import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, onTestFinished, test } from 'vitest';
import { strict as assert } from 'node:assert';
import { testMatch } from '@leyyo/core/testing';
import { LlmSuiteLock } from '@leyyo/llm-testing';

let run = 0;

/** A lock name of the test, with the folder it uses; removed at the end. */
function named(): { name: string; folder: string } {
  run += 1;
  const name = `t-${String(process.pid)}-${String(run)}`;
  const folder = join(tmpdir(), 'leyyo-llm-suite', name);
  onTestFinished(() => rm(folder, { recursive: true, force: true }));
  return { name, folder };
}

/** The id of a process that ended. */
function gone(): number {
  return spawnSync(process.execPath, ['-e', '']).pid;
}

describe('the lock of suites that share a server', () => {
  test('[llm-t370] a second suite gets the lock only when the first gave it back, and the file names the process that has it', async () => {
    const { name, folder } = named();
    const [first, second] = [new LlmSuiteLock(name), new LlmSuiteLock(name)];
    await first.acquire();
    assert.equal(await readFile(join(folder, 'lock'), 'utf8'), String(process.pid));
    const order: string[] = [];
    const waiting = second.acquire().then(() => order.push('second'));
    // The second left its ticket: it waits.
    await tickets(folder, 1);
    assert.equal(second.isHeld, false);
    order.push('released');
    await first.release();
    await waiting;
    testMatch.same(order, ['released', 'second']);
    assert.equal(first.isHeld, false);
    assert.equal(second.isHeld, true);
    await second.release();
    testMatch.same(await readdir(folder), []);
    // Without the lock a release does nothing.
    await assert.doesNotReject(second.release());
  });

  test('[llm-t371] the one that waits longer goes first: a suite that gives the lock back and asks again lets the other in between', async () => {
    const { name, folder } = named();
    const [a, b] = [new LlmSuiteLock(name), new LlmSuiteLock(name)];
    const order: string[] = [];
    await a.acquire();
    const other = b.acquire().then(() => order.push('b'));
    await tickets(folder, 1);
    await a.release();
    const again = a.acquire().then(() => order.push('a again'));
    await other;
    assert.equal(a.isHeld, false);
    await b.release();
    await again;
    testMatch.same(order, ['b', 'a again']);
    await a.release();
  });

  test('[llm-t372] a lock and a ticket left by a process that is gone are ignored', async () => {
    const { name, folder } = named();
    const dead = gone();
    await mkdir(folder, { recursive: true });
    await writeFile(join(folder, 'lock'), String(dead));
    await writeFile(join(folder, `wait-${String(dead)}-1`), '');
    const lock = new LlmSuiteLock(name);
    await lock.acquire();
    assert.equal(await readFile(join(folder, 'lock'), 'utf8'), String(process.pid));
    testMatch.same(await readdir(folder), ['lock']);
    await lock.release();
  });

  test('[llm-t373] an aborted wait ends with the reason of the signal, takes nothing and leaves no ticket', async () => {
    const { name, folder } = named();
    const [holder, late] = [new LlmSuiteLock(name), new LlmSuiteLock(name)];
    await holder.acquire();
    const controller = new AbortController();
    const waiting = late.acquire(controller.signal);
    await tickets(folder, 1);
    controller.abort();
    await assert.rejects(waiting, (e: unknown) => e === controller.signal.reason);
    assert.equal(late.isHeld, false);
    testMatch.same(await readdir(folder), ['lock']);
    await holder.release();
  });
});

/** Resolves when that many tickets wait in the folder. */
async function tickets(folder: string, count: number): Promise<void> {
  for (;;) {
    const waiting = (await readdir(folder)).filter((f) => f.startsWith('wait-'));
    if (waiting.length === count) {
      return;
    }
    await new Promise((resolve) => setImmediate(resolve));
  }
}
