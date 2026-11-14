import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-mistral', () => import('@leyyo/llm-mistral'));
