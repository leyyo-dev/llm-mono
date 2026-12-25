import { llmResilienceSuite } from '@leyyo/llm-testing';
import { LlmGoogle } from '@leyyo/llm-google';

/** One event of `streamGenerateContent`. */
const sse = (parts: readonly unknown[], finish?: string): string =>
  `data: ${JSON.stringify({
    candidates: [
      {
        index: 0,
        content: { role: 'model', parts },
        ...(finish === undefined ? {} : { finishReason: finish }),
      },
    ],
    modelVersion: 'gemini-2.5-flash',
  })}\n\n`;

llmResilienceSuite({
  attach: (name, baseUrl, streamIdleTimeoutMs) =>
    LlmGoogle.create(name)
      .configure({ model: 'gemini-2.5-flash', apiKey: 'none', baseUrl, streamIdleTimeoutMs })
      .attach(),
  contentType: 'text/event-stream',
  // Gemini sends the input of a call whole: the events before it bring no text.
  toolCall: (pieces) => [
    ...pieces.map(() => sse([{ text: '' }])),
    sse([{ functionCall: { name: 'get_weather', args: { city: 'Paris' } } }], 'STOP'),
  ],
});
