import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  DeveloperError,
  HookSet,
  sourceHooks,
  type HookTransport,
  type SourceClosed,
  type SourceOpened,
} from '@leyyo/core';
import { LlmMemory, llms, type LlmHook } from '@leyyo/llm';

/** Lets the hooks, which run after the work without being awaited, finish. */
const flush = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

/** A transport that keeps what it was sent. */
function recordingTransport(sent: { channel: string; data: object }[]): HookTransport {
  return {
    send: (channel, data) => {
      sent.push({ channel, data });
      return Promise.resolve();
    },
    request: () => Promise.reject(new Error('not used')),
    consume: () => Promise.resolve(() => Promise.resolve()),
  };
}

afterEach(() => {
  llms.$testReset();
  sourceHooks.$testReset();
  vi.restoreAllMocks();
});

describe('[8.1] hooks of the LLM connections', () => {
  it('[8.1.1] a hook object gets opened and closed with the fields of the connection', async () => {
    const opened: SourceOpened[] = [];
    const closed: SourceClosed[] = [];
    const hook: LlmHook = {
      opened: (e) => {
        opened.push(e);
      },
      closed: (e) => {
        closed.push(e);
      },
    };
    llms.hook(hook);
    const db = LlmMemory.create('social').configure({ model: 'memory' }).attach();
    await db.connect();
    await flush();
    expect(opened).toHaveLength(1);
    expect(opened[0]).toMatchObject({
      area: 'llm',
      tech: 'memory',
      name: 'social',
      given: 'options',
      fields: { model: 'memory' },
      omitted: [],
      hasNative: false,
    });
    expect(opened[0]?.driver).toMatch(/LlmMemory$/);
    expect(opened[0]?.sharedWith).toBeUndefined();
    expect(Date.parse(opened[0]?.openedAt ?? '')).not.toBeNaN();
    expect(closed).toHaveLength(0);

    await db.close();
    await flush();
    expect(closed).toHaveLength(1);
    expect(closed[0]).toMatchObject({ area: 'llm', tech: 'memory', name: 'social' });
    expect(closed[0]?.openMs).toBeGreaterThanOrEqual(0);
    expect(Date.parse(closed[0]?.closedAt ?? '')).not.toBeNaN();
  });

  it('[8.1.2] a transport gets the events on llm.opened and llm.closed', async () => {
    const sent: { channel: string; data: object }[] = [];
    llms.hook(recordingTransport(sent));
    const db = LlmMemory.create().configure({}).attach();
    await db.connect();
    await db.close();
    await flush();
    expect(sent.map((s) => s.channel)).toEqual(['llm.opened', 'llm.closed']);
    expect(sent[0]?.data).toMatchObject({ area: 'llm', tech: 'memory', name: 'main' });
    expect(sent[1]?.data).toMatchObject({ area: 'llm', tech: 'memory', name: 'main' });
  });

  it('[8.1.3] without a hook nothing is built', async () => {
    // Without a hook the base stops at `isIdle`; no event is built or emitted.
    const emit = vi.spyOn(HookSet.prototype as unknown as { _emit(): void }, '_emit');
    const db = LlmMemory.create().configure({}).attach();
    await db.connect();
    await db.close();
    await flush();
    expect(emit).not.toHaveBeenCalled();
  });

  it('[8.1.4] a failing hook or transport fails neither connect nor close', async () => {
    llms.hook({
      opened: () => {
        throw new Error('hook down');
      },
      closed: () => Promise.reject(new Error('hook down')),
    });
    llms.hook({
      send: () => Promise.reject(new Error('transport down')),
      request: () => Promise.reject(new Error('not used')),
      consume: () => Promise.resolve(() => Promise.resolve()),
    });
    const db = LlmMemory.create().configure({}).attach();
    await expect(db.connect()).resolves.toBeUndefined();
    expect(db.isConnected).toBe(true);
    await expect(db.close()).resolves.toBeUndefined();
    await flush();
  });

  it('[8.1.5] $testReset forgets the hooks', async () => {
    const opened: SourceOpened[] = [];
    llms.hook({ opened: (e) => void opened.push(e) });
    llms.$testReset();
    const db = LlmMemory.create().configure({}).attach();
    await db.connect();
    await flush();
    expect(opened).toHaveLength(0);
  });

  it('[8.1.6] a connection with its own hook sends only to it, not to the hook of llms', async () => {
    const area: string[] = [];
    const own: string[] = [];
    llms.hook({ opened: (e) => void area.push(e.name), closed: (e) => void area.push(e.name) });
    const db = LlmMemory.create('summary')
      .configure({})
      .hook({ opened: (e) => void own.push(`opened:${e.name}`) })
      .hook({ closed: (e) => void own.push(`closed:${e.name}`) })
      .attach();
    await db.connect();
    await db.close();
    await flush();
    expect(own).toEqual(['opened:summary', 'closed:summary']);
    expect(area).toEqual([]);
  });

  it('[8.1.7] another connection without its own hook still sends to the hook of llms', async () => {
    const area: string[] = [];
    const own: string[] = [];
    llms.hook({ opened: (e) => void area.push(e.name) });
    const mine = LlmMemory.create('summary')
      .configure({})
      .hook({ opened: (e) => void own.push(e.name) })
      .attach();
    const other = LlmMemory.create('chat').configure({}).attach();
    await mine.connect();
    await other.connect();
    await flush();
    expect(own).toEqual(['summary']);
    expect(area).toEqual(['chat']);
  });

  it('[8.1.8] a hook of llms with override takes the events of a connection with its own hook', async () => {
    const area: string[] = [];
    const own: string[] = [];
    llms.hook({ opened: (e) => void area.push(e.name) }, { override: true });
    const db = LlmMemory.create('summary')
      .configure({})
      .hook({ opened: (e) => void own.push(e.name) })
      .attach();
    await db.connect();
    await flush();
    expect(area).toEqual(['summary']);
    expect(own).toEqual([]);
  });

  it('[8.1.9] a hook of every data source reaches an LLM connection', async () => {
    const sent: { channel: string; data: object }[] = [];
    sourceHooks.hook(recordingTransport(sent));
    const db = LlmMemory.create().configure({}).attach();
    await db.connect();
    await db.close();
    await flush();
    expect(sent.map((s) => s.channel)).toEqual(['llm.opened', 'llm.closed']);
    expect(sent[0]?.data).toMatchObject({ area: 'llm', tech: 'memory', name: 'main' });
  });

  it('[8.1.10] .hook(...) after attach is refused', () => {
    const setup = LlmMemory.create().configure({});
    setup.attach();
    expect(() => setup.hook({})).toThrow(DeveloperError);
    expect(() => setup.hook({})).toThrow(/already attached/);
  });
});
