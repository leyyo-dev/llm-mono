import { afterEach, describe, expect, it, vi } from 'vitest';
import { config, connections, Injectable, ServiceUnavailableError } from '@leyyo/core';
import '@leyyo/app-infra';
import { health } from '@leyyo/app-infra';
import {
  InjectLlm,
  LlmAuthenticationError,
  LlmHost,
  LlmTimeoutError,
  LlmUnavailableError,
  llms,
  type LlmBase,
  type LlmChatRequest,
} from '@leyyo/llm';
import { fakeLibraryError, FakeLlm } from './fake.ts';

const HELLO: LlmChatRequest = { messages: [{ role: 'user', content: 'Hello' }] };

afterEach(() => {
  vi.useRealTimers();
  connections.$testReset();
  llms.$testReset();
  health.$testReset();
  config.$testReset();
});

describe('[5.1] health checks', () => {
  it('[5.1.1] every connection gets a non-critical check once @leyyo/app-infra is loaded', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const main = FakeLlm.create('main').configure({}).attach();
    const host = new LlmHost();
    await host.connect();
    expect((await health.check()).components['llm-main']).toMatchObject({
      status: 'UP',
      critical: false,
    });
    expect(main.native.calls).toContain('check');
    await host.close();
  });

  it('[5.1.2] ping fails on a closed model', async () => {
    const llm = FakeLlm.create('closed').configure({}).attach();
    await expect(llm.ping()).rejects.toThrow(LlmUnavailableError);
  });
  it('[5.1.3] an optional connection that cannot open lets the start go on, fails fast and comes back', async () => {
    vi.useFakeTimers();
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const local = FakeLlm.create('local').configure({ model: 'fake-1' }).optional().attach();
    local.failOpen = fakeLibraryError('unavailable', 'refused');
    const host = new LlmHost();
    await host.connect();
    expect((await health.check()).components['llm-local']).toMatchObject({
      status: 'DOWN',
      critical: false,
      required: false,
    });
    await expect(local.chat(HELLO)).rejects.toBeInstanceOf(LlmUnavailableError);
    local.failOpen = undefined;
    await vi.advanceTimersByTimeAsync(1000);
    expect(connections.find('llm', 'local')?.isUp).toBe(true);
    await local.chat(HELLO);
    await host.close();
  });

  it('[5.1.4] an optional provider found unavailable by a call fails fast until a ping answers', async () => {
    vi.useFakeTimers();
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const remote = FakeLlm.create('remote').configure({ model: 'fake-1' }).optional().attach();
    const host = new LlmHost();
    await host.connect();
    remote.native.next = fakeLibraryError('unavailable', 'refused');
    await expect(remote.chat(HELLO)).rejects.toBeInstanceOf(LlmUnavailableError);
    expect(connections.find('llm', 'remote')?.isUp).toBe(false);
    const calls = remote.native.calls.length;
    await expect(remote.chat(HELLO)).rejects.toBeInstanceOf(LlmUnavailableError);
    expect(remote.native.calls.length).toBe(calls);
    await vi.advanceTimersByTimeAsync(1000);
    expect(remote.native.calls).toContain('check');
    expect(connections.find('llm', 'remote')?.isUp).toBe(true);
    await remote.chat(HELLO);
    await host.close();
  });

  it('[5.1.5] a required connection that cannot open stops the start', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const main = FakeLlm.create('required').configure({}).attach();
    main.failOpen = fakeLibraryError('unavailable', 'refused');
    await expect(new LlmHost().connect()).rejects.toBeInstanceOf(LlmUnavailableError);
  });

  it('[5.1.6] the classes that inject a connection are its users', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    FakeLlm.create('assistant').configure({}).attach();
    @Injectable()
    class AssistantService {
      @InjectLlm('assistant') accessor llm!: LlmBase;
    }
    const host = new LlmHost();
    await host.connect();
    expect(new AssistantService().llm.name).toBe('assistant');
    expect((await health.check()).components['llm-assistant']).toMatchObject({
      required: true,
      usedBy: ['AssistantService'],
    });
    await host.close();
  });
  it('[5.1.7] a timeout or refused credentials leave an optional connection up', async () => {
    config.load({ sources: [{ name: 'test', keys: () => [], get: () => undefined }] });
    const remote = FakeLlm.create('slow')
      .configure({ model: 'fake-1', timeoutMs: 20 })
      .optional()
      .attach();
    const host = new LlmHost();
    await host.connect();
    remote.native.hold = () => new Promise(() => undefined);
    await expect(remote.chat(HELLO)).rejects.toBeInstanceOf(LlmTimeoutError);
    expect(connections.find('llm', 'slow')?.isUp).toBe(true);
    remote.native.hold = undefined;
    remote.native.next = fakeLibraryError('auth', 'bad key');
    const error = await remote.chat(HELLO).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(LlmAuthenticationError);
    expect(error).not.toBeInstanceOf(ServiceUnavailableError);
    expect(connections.find('llm', 'slow')?.isUp).toBe(true);
    expect((await remote.chat(HELLO)).text).toBe('ok');
    await host.close();
  });
});
