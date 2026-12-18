import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-jina', () => import('@leyyo/llm-jina'));
