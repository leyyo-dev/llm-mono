import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-testing', () => import('@leyyo/llm-testing'));
