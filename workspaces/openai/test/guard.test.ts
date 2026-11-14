import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-openai', () => import('@leyyo/llm-openai'));
