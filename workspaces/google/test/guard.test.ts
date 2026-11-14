import { guardSuite } from '@leyyo/test/vitest';

guardSuite(1, '@leyyo/llm-google', () => import('@leyyo/llm-google'));
