import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-azure-openai', () => import('@leyyo/llm-azure-openai'));
