import { crc32 } from 'node:zlib';
import { llmResilienceSuite } from '@leyyo/llm-testing';
import { LlmBedrock } from '@leyyo/llm-bedrock';

/** One message of the AWS event-stream format: an event of `type` with a JSON payload. */
const frameOf = (type: string, payload: unknown): Buffer => {
  const headers = Buffer.concat(
    [
      [':message-type', 'event'],
      [':event-type', type],
      [':content-type', 'application/json'],
    ].map(([name = '', value = '']) => {
      const head = Buffer.alloc(1);
      head.writeUInt8(name.length);
      const length = Buffer.alloc(2);
      length.writeUInt16BE(value.length);
      return Buffer.concat([head, Buffer.from(name), Buffer.from([7]), length, Buffer.from(value)]);
    }),
  );
  const body = Buffer.from(JSON.stringify(payload));
  const prelude = Buffer.alloc(8);
  prelude.writeUInt32BE(12 + headers.length + body.length + 4, 0);
  prelude.writeUInt32BE(headers.length, 4);
  const preludeCrc = Buffer.alloc(4);
  preludeCrc.writeUInt32BE(crc32(prelude));
  const message = Buffer.concat([prelude, preludeCrc, headers, body]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(message));
  return Buffer.concat([message, crc]);
};

llmResilienceSuite({
  attach: (name, endpoint, streamIdleTimeoutMs) =>
    LlmBedrock.create(name)
      .configure({
        model: 'model-a',
        region: 'us-east-1',
        endpoint,
        accessKeyId: 'test',
        secretAccessKey: 'test',
        streamIdleTimeoutMs,
      })
      .native({ maxAttempts: 1 })
      .attach(),
  contentType: 'application/vnd.amazon.eventstream',
  quotaHeaders: { 'x-amzn-errortype': 'ThrottlingException' },
  isHttp2: true,
  toolCall: (pieces) => [
    frameOf('messageStart', { role: 'assistant' }),
    frameOf('contentBlockStart', {
      contentBlockIndex: 0,
      start: { toolUse: { toolUseId: 't1', name: 'get_weather' } },
    }),
    ...pieces.map((json) =>
      frameOf('contentBlockDelta', { contentBlockIndex: 0, delta: { toolUse: { input: json } } }),
    ),
    frameOf('contentBlockStop', { contentBlockIndex: 0 }),
    frameOf('messageStop', { stopReason: 'tool_use' }),
    frameOf('metadata', {
      usage: { inputTokens: 5, outputTokens: 9, totalTokens: 14 },
      metrics: { latencyMs: 1 },
    }),
  ],
});
