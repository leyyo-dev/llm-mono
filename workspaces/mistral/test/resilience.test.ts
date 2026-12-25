import { llmResilienceSuite } from '@leyyo/llm-testing';
import { LlmMistral } from '@leyyo/llm-mistral';

/** One event of a streamed chat completion. */
const sse = (delta: unknown, finish: string | null = null): string =>
  `data: ${JSON.stringify({
    id: 'c1',
    object: 'chat.completion.chunk',
    created: 1,
    model: 'mistral-small-latest',
    choices: [{ index: 0, delta, finish_reason: finish }],
  })}\n\n`;

llmResilienceSuite({
  attach: (name, baseUrl, streamIdleTimeoutMs) =>
    LlmMistral.create(name)
      .configure({ model: 'mistral-small-latest', apiKey: 'none', baseUrl, streamIdleTimeoutMs })
      .native({ retryConfig: { strategy: 'none' } })
      .attach(),
  contentType: 'text/event-stream',
  toolCall: (pieces) => [
    sse({
      role: 'assistant',
      content: '',
      tool_calls: [
        {
          index: 0,
          id: 'aaaaaaaa1',
          type: 'function',
          function: { name: 'get_weather', arguments: '' },
        },
      ],
    }),
    ...pieces.map((json) =>
      sse({ tool_calls: [{ index: 0, function: { name: '', arguments: json } }] }),
    ),
    sse({ content: '' }, 'tool_calls'),
    'data: [DONE]\n\n',
  ],
});
