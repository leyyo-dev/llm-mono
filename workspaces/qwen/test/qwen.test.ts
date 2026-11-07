import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest';
import { LlmUnavailableError, llms } from '@leyyo/llm';
import { llmSuite } from '@leyyo/llm/testing';
import { QwenLlmModel } from '@leyyo/llm-qwen';

const apiKey = process.env['DASHSCOPE_API_KEY'];

describe.skipIf(apiKey === undefined)('[2] the shared suite on Qwen', () => {
  llmSuite(2, {
    attach: (name) =>
      QwenLlmModel.create(name)
        .llm({ model: 'qwen-plus', embeddingModel: 'text-embedding-v4' })
        .qwen({ apiKey: apiKey ?? '' })
        .attach(),
  });
});

describe('[3.1] Qwen', () => {
  const bodies: Record<string, unknown>[] = [];
  let server: Server;
  let url = '';

  beforeAll(async () => {
    server = createServer((request, response) => {
      let body = '';
      request.on('data', (chunk: Buffer) => {
        body += chunk.toString();
      });
      request.on('end', () => {
        bodies.push(JSON.parse(body) as Record<string, unknown>);
        response.setHeader('content-type', 'application/json');
        response.end(
          JSON.stringify({
            id: 'x',
            object: 'chat.completion',
            created: 0,
            model: 'qwen-plus',
            choices: [
              {
                index: 0,
                message: { role: 'assistant', content: '{"city":"Paris"}' },
                finish_reason: 'stop',
              },
            ],
            usage: { prompt_tokens: 5, completion_tokens: 3, total_tokens: 8 },
          }),
        );
      });
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    url = `http://127.0.0.1:${String((server.address() as AddressInfo).port)}`;
  });

  afterAll(async () => {
    await new Promise((resolve) => server.close(resolve));
  });

  afterEach(() => {
    llms.$testReset();
  });

  it('[3.1.1] sends max_tokens and asks for a JSON object with the schema in the system prompt', async () => {
    const llm = QwenLlmModel.create('local')
      .llm({ model: 'qwen-plus' })
      .qwen({ apiKey: 'none', baseURL: url })
      .attach();
    await llm.connect();
    const response = await llm.chat({
      system: 'Be exact.',
      messages: [{ role: 'user', content: 'Paris' }],
      maxTokens: 20,
      output: { schema: { type: 'object', properties: { city: { type: 'string' } } } },
    });
    expect(response.output).toEqual({ city: 'Paris' });
    expect(response.usage).toEqual({ inputTokens: 5, outputTokens: 3 });
    const body = bodies.at(-1);
    expect(body).toMatchObject({ model: 'qwen-plus', max_tokens: 20 });
    expect(body?.['response_format']).toEqual({ type: 'json_object' });
    const messages = body?.['messages'] as { role: string; content: string }[];
    expect(messages[0]?.role).toBe('system');
    expect(messages[0]?.content).toMatch(/^Be exact\.\n\nAnswer only with a JSON object/);
    expect(messages[0]?.content).toContain('"city"');
    await llm.chat({ messages: [{ role: 'user', content: 'Hi' }] });
    expect(bodies.at(-1)?.['response_format']).toBeUndefined();
    expect(llm.tech).toBe('qwen');
  });

  it('[3.1.2] the region picks the address; a server that cannot be reached is unavailable', async () => {
    const china = QwenLlmModel.create('china')
      .llm({ model: 'qwen-plus' })
      .qwen({ apiKey: 'x', region: 'china' })
      .attach();
    await china.connect();
    expect(china.native.baseURL).toBe('https://dashscope.aliyuncs.com/compatible-mode/v1');
    const missing = QwenLlmModel.create('missing')
      .llm({ model: 'qwen-plus' })
      .qwen({ apiKey: 'x', baseURL: 'http://127.0.0.1:1', maxRetries: 0 })
      .attach();
    await missing.connect();
    await expect(missing.chat({ messages: [{ role: 'user', content: 'Hi' }] })).rejects.toThrow(
      LlmUnavailableError,
    );
  });
});
