import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-ollama', () => import('@leyyo/llm-ollama'));
