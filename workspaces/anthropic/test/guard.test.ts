import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-anthropic', () => import('@leyyo/llm-anthropic'));
