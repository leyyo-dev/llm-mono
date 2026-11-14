import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm', () => import('@leyyo/llm'));
