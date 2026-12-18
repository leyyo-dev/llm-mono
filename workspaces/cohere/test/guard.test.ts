import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-cohere', () => import('@leyyo/llm-cohere'));
