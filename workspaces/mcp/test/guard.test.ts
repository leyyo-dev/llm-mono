import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-mcp', () => import('@leyyo/llm-mcp'));
