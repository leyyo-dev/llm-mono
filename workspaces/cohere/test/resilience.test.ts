import { llmResilienceSuite } from '@leyyo/llm-testing';
import { LlmCohere } from '@leyyo/llm-cohere';

/** One server-sent event of the chat API v2. */
const sse = (event: Record<string, unknown>): string => `data: ${JSON.stringify(event)}\n\n`;

llmResilienceSuite({
  attach: (name, baseUrl, streamIdleTimeoutMs) =>
    LlmCohere.create(name)
      .configure({ model: 'command-a-03-2025', apiKey: 'none', baseUrl, streamIdleTimeoutMs })
      .attach(),
  contentType: 'text/event-stream',
  toolCall: (pieces) => [
    sse({ type: 'message-start', id: 'm1', delta: { message: { role: 'assistant' } } }),
    sse({
      type: 'tool-call-start',
      index: 0,
      delta: {
        message: {
          tool_calls: {
            id: 't1',
            type: 'function',
            function: { name: 'get_weather', arguments: '' },
          },
        },
      },
    }),
    ...pieces.map((json) =>
      sse({
        type: 'tool-call-delta',
        index: 0,
        delta: { message: { tool_calls: { function: { arguments: json } } } },
      }),
    ),
    sse({ type: 'tool-call-end', index: 0 }),
    sse({ type: 'message-end', delta: { finish_reason: 'TOOL_CALL' } }),
  ],
});
