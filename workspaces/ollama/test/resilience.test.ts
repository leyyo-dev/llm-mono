import { llmResilienceSuite } from '@leyyo/llm-testing';
import { LlmOllama } from '@leyyo/llm-ollama';

/** One line of a streamed `/api/chat`. */
const line = (message: Record<string, unknown>, done = false): string =>
  `${JSON.stringify({
    model: 'qwen',
    created_at: '2026-12-24T00:00:00Z',
    message: { role: 'assistant', content: '', ...message },
    done,
    ...(done ? { done_reason: 'stop', prompt_eval_count: 5, eval_count: 9 } : {}),
  })}\n`;

llmResilienceSuite({
  attach: (name, baseUrl, streamIdleTimeoutMs) =>
    LlmOllama.create(name).configure({ model: 'qwen', baseUrl, streamIdleTimeoutMs }).attach(),
  contentType: 'application/x-ndjson',
  // Ollama sends a call whole: the lines before it bring no text.
  toolCall: (pieces) => [
    ...pieces.map(() => line({})),
    line({
      tool_calls: [{ function: { name: 'get_weather', arguments: { city: 'Paris' } } }],
    }),
    line({}, true),
  ],
});
