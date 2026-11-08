import { describe, expect, it, vi } from 'vitest';
import { packageGuard, type DeveloperError } from '@leyyo/core';
import '@leyyo/llm-azure-openai';

describe('[1.1] one copy per process', () => {
  it('[1.1.1] the key is set on globalThis under the shared symbol', () => {
    expect(
      (globalThis as Record<symbol, unknown>)[Symbol.for('@leyyo/llm-azure-openai/registry')],
    ).toBe(true);
    expect(packageGuard.has('@leyyo/llm-azure-openai')).toBe(true);
  });

  it('[1.1.2] importing the package again throws a duplicate-package error with its name', async () => {
    vi.resetModules();
    packageGuard.$testReset('@leyyo/core');
    const error = await import('@leyyo/llm-azure-openai').then(
      () => undefined,
      (e: unknown) => e,
    );
    expect((error as DeveloperError).code).toBe('leyyo.core.package.duplicate');
    expect((error as DeveloperError).params['packageName']).toBe('@leyyo/llm-azure-openai');
  });
});
