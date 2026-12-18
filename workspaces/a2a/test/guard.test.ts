import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-a2a', () => import('@leyyo/llm-a2a'));
