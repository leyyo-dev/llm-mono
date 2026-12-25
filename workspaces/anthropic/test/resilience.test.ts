import { llmResilienceSuite } from '@leyyo/llm-testing';
import { LlmAnthropic } from '@leyyo/llm-anthropic';

/** One server-sent event of the Messages API. */
const sse = (event: { readonly type: string } & Record<string, unknown>): string =>
  `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`;

llmResilienceSuite({
  attach: (name, baseUrl, streamIdleTimeoutMs) =>
    LlmAnthropic.create(name)
      .configure({ model: 'claude-haiku-5-5', apiKey: 'none', baseUrl, streamIdleTimeoutMs })
      .native({ maxRetries: 0 })
      .attach(),
  contentType: 'text/event-stream',
  toolCall: (pieces) => [
    sse({
      type: 'message_start',
      message: {
        id: 'm1',
        type: 'message',
        role: 'assistant',
        model: 'claude-haiku-5-5',
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage: { input_tokens: 5, output_tokens: 1 },
      },
    }),
    sse({
      type: 'content_block_start',
      index: 0,
      content_block: { type: 'tool_use', id: 't1', name: 'get_weather', input: {} },
    }),
    ...pieces.map((json) =>
      sse({
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'input_json_delta', partial_json: json },
      }),
    ),
    sse({ type: 'content_block_stop', index: 0 }),
    sse({
      type: 'message_delta',
      delta: { stop_reason: 'tool_use', stop_sequence: null },
      usage: { output_tokens: 9 },
    }),
    sse({ type: 'message_stop' }),
  ],
});
