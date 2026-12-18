import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-voyage', () => import('@leyyo/llm-voyage'));
