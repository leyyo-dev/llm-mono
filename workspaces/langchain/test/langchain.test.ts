import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AIMessage,
  ChatMessage,
  type AIMessageChunk,
  HumanMessage,
  SystemMessage,
  ToolMessage,
  type UsageMetadata,
} from '@langchain/core/messages';
import { tool } from '@langchain/core/tools';
import { DeveloperError } from '@leyyo/core';
import { testTool } from '@leyyo/core/testing';
import {
  LlmCancelledError,
  LlmMemory,
  LlmRequestError,
  llms,
  type LlmChatResponse,
} from '@leyyo/llm';
import { LeyyoChatModel, LeyyoEmbeddings } from '@leyyo/llm-langchain';

/** The memory model of the tests, open. */
let llm: LlmMemory;

/** A tool of LangChain with a JSON schema. */
const lookup = tool((input: { word: string }) => `found ${input.word}`, {
  name: 'lookup',
  description: 'Looks a word up',
  schema: { type: 'object', properties: { word: { type: 'string' } }, required: ['word'] },
});

/** The feature named by a refusal of the package. */
async function refusedOf(call: Promise<unknown>): Promise<string> {
  const e = await call.catch((x: unknown) => x);
  expect(e).toBeInstanceOf(DeveloperError);
  expect((e as DeveloperError).code).toBe('leyyo.llm.langchain.unsupported');
  return String((e as DeveloperError).params['feature']);
}

beforeEach(async () => {
  llm = LlmMemory.create('mem')
    .configure({
      model: 'memory',
      embeddingModel: 'memory-embed',
      models: ['memory', 'memory-embed'],
      dimensions: 8,
    })
    .attach();
  await llm.connect();
});

afterEach(async () => {
  await llm.close();
  llms.$testReset();
});

describe('[2.1] chat model', () => {
  it('[2.1.1] answers with the text, the finish reason and the usage', async () => {
    const model = new LeyyoChatModel({ llm: 'mem', maxTokens: 5, temperature: 0.5, topP: 0.9 });
    const answer = await model.invoke([
      new SystemMessage('Be short.'),
      new HumanMessage('hello there'),
    ]);
    expect(answer.content).toBe('hello there');
    expect(answer.response_metadata['finish_reason']).toBe('stop');
    expect(answer.response_metadata['model_name']).toBe('memory');
    expect(answer.usage_metadata).toEqual({ input_tokens: 4, output_tokens: 2, total_tokens: 6 });
    const prompt = llm.native.prompts[0];
    expect(prompt?.system).toBe('Be short.');
    expect(prompt?.maxTokens).toBe(5);
    expect(prompt?.temperature).toBe(0.5);
    expect(prompt?.topP).toBe(0.9);
  });

  it('[2.1.2] streams the text, then the usage and the finish reason', async () => {
    const model = new LeyyoChatModel({ llm, model: 'memory', stop: ['three'] });
    let whole: AIMessageChunk | undefined;
    const texts: string[] = [];
    for await (const chunk of await model.stream('one two three')) {
      texts.push(chunk.text);
      whole = whole === undefined ? chunk : whole.concat(chunk);
    }
    expect(texts.join('')).toBe('one two ');
    expect(whole?.response_metadata['finish_reason']).toBe('stop');
    expect((whole?.usage_metadata as UsageMetadata | undefined)?.output_tokens).toBe(2);
    expect(llm.native.prompts[0]?.stop).toEqual(['three']);
  });

  it('[2.1.3] calls bound tools and sends their results back', async () => {
    const model = new LeyyoChatModel({ llm: 'mem' }).bindTools([lookup], { tool_choice: 'any' });
    const human = new HumanMessage('find it');
    const call = await model.invoke([human]);
    expect(call.tool_calls?.map((c) => [c.name, c.args])).toEqual([['lookup', { word: 'text' }]]);
    expect(call.response_metadata['finish_reason']).toBe('tool-calls');
    expect(llm.native.prompts[0]?.toolChoice).toBe('required');
    const result = new ToolMessage({
      content: 'found text',
      tool_call_id: call.tool_calls?.[0]?.id ?? '',
    });
    const plain = new LeyyoChatModel({ llm: 'mem' }).bindTools([lookup]);
    const answer = await plain.invoke([human, call, result]);
    expect(answer.content).toBe('found text');
    expect(llm.native.prompts[1]?.messages[2]).toEqual({
      role: 'tool',
      content: [
        { type: 'tool-result', id: call.tool_calls?.[0]?.id, name: 'lookup', output: 'found text' },
      ],
    });
  });

  it('[2.1.4] takes the tool choice by name and in the shape of OpenAI', async () => {
    const other = {
      type: 'function',
      function: { name: 'other', description: 'Other', parameters: { type: 'object' } },
    };
    const model = new LeyyoChatModel({ llm: 'mem' });
    const byName = await model.bindTools([lookup, other], { tool_choice: 'other' }).invoke('hi');
    expect(byName.tool_calls?.[0]?.name).toBe('other');
    await model
      .bindTools([lookup, other], {
        tool_choice: { type: 'function', function: { name: 'lookup' } },
      })
      .invoke('hi');
    expect(llm.native.prompts[1]?.toolChoice).toEqual({ name: 'lookup' });
    const none = await model.bindTools([lookup], { tool_choice: 'none' }).invoke('lookup');
    expect(none.tool_calls).toEqual([]);
  });

  it('[2.1.5] gives structured output, with the raw message when asked', async () => {
    const schema = {
      title: 'city',
      type: 'object',
      properties: { name: { type: 'string' }, size: { type: 'number', minimum: 3 } },
      required: ['name', 'size'],
    };
    const model = new LeyyoChatModel({ llm: 'mem' });
    expect(await model.withStructuredOutput(schema).invoke('a city')).toEqual({
      name: 'text',
      size: 3,
    });
    expect(llm.native.prompts[0]?.output?.name).toBe('city');
    const raw = await model.withStructuredOutput(schema, { includeRaw: true }).invoke('a city');
    expect(raw.parsed).toEqual({ name: 'text', size: 3 });
    expect(raw.raw.content).toBe('{"name":"text","size":3}');
    const called = await model
      .withStructuredOutput(schema, { method: 'functionCalling', name: 'city' })
      .invoke('a city');
    expect(called).toEqual({ name: 'text', size: 3 });
    expect(llm.native.prompts[2]?.toolChoice).toEqual({ name: 'city' });
  });

  it('[2.1.6] sends images and files of the blocks LangChain has', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoChatModel({ llm: 'mem' });
    await model
      .invoke([
        new HumanMessage({
          content: [
            { type: 'text', text: 'look' },
            { type: 'image_url', image_url: { url: 'data:image/png;base64,AQID' } },
            { type: 'image', url: 'https://example.com/a.jpg', mimeType: 'image/jpeg' },
            {
              type: 'file',
              data: 'AAAA',
              mimeType: 'application/pdf',
              metadata: { filename: 'a.pdf' },
            },
          ],
        }),
      ])
      .catch(() => undefined);
    const sent = chat.mock.calls[0]?.[0].messages[0]?.content;
    expect(sent).toEqual([
      { type: 'text', text: 'look' },
      { type: 'image', mediaType: 'image/png', data: 'AQID' },
      { type: 'image', mediaType: 'image/jpeg', url: 'https://example.com/a.jpg' },
      { type: 'file', mediaType: 'application/pdf', name: 'a.pdf', data: 'AAAA' },
    ]);
  });

  it('[2.1.7] lets the errors of the LLM through unchanged', async () => {
    const unknown = new LeyyoChatModel({ llm: 'mem', model: 'unknown' });
    expect(await testTool.rejectionOf(unknown.invoke('hi'))).toBeInstanceOf(LlmRequestError);
    const streamed = async (): Promise<void> => {
      for await (const chunk of await unknown.stream('hi')) {
        expect(chunk).toBeUndefined();
      }
    };
    expect(await testTool.rejectionOf(streamed())).toBeInstanceOf(LlmRequestError);
  });

  it('[2.1.8] refuses what a Leyyo request has no place for', async () => {
    const model = new LeyyoChatModel({ llm: 'mem' });
    expect(await refusedOf(model.invoke([new HumanMessage('a'), new SystemMessage('late')]))).toBe(
      'a system message after the first message',
    );
    expect(await refusedOf(model.invoke([new ChatMessage('a', 'critic')]))).toBe(
      'a generic message',
    );
    expect(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({ content: '', tool_calls: [{ name: 'lookup', args: {} }] }),
        ]),
      ),
    ).toBe('a call of the tool lookup without an id');
    expect(
      await refusedOf(
        model.invoke([new HumanMessage({ content: [{ type: 'video', data: 'AA' }] })]),
      ),
    ).toBe('a video block in a human message');
    expect(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'lookup', args: {} }] }),
          new ToolMessage({ content: 'x', tool_call_id: 'c2' }),
        ]),
      ),
    ).toBe('the result of the unknown tool call c2');
    expect(() => new LeyyoChatModel().llm).toThrow(DeveloperError);
  });

  it('[2.1.9] gives reasoning and sends it back with its signature', async () => {
    const response: LlmChatResponse = {
      model: 'memory',
      message: {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'hm', signature: 'sig' },
          { type: 'text', text: 'yes' },
        ],
      },
      text: 'yes',
      toolCalls: [],
      finish: 'stop',
      usage: { inputTokens: 10, outputTokens: 6, cachedInputTokens: 4, reasoningTokens: 2 },
    };
    const chat = vi.spyOn(llm, 'chat').mockResolvedValue(response);
    const model = new LeyyoChatModel({ llm: 'mem' });
    const answer = await model.invoke('think', { reasoning: { effort: 'high' } });
    expect(chat.mock.calls[0]?.[0].reasoning).toEqual({ effort: 'high' });
    expect(answer.content).toEqual([
      { type: 'reasoning', reasoning: 'hm', extras: { signature: 'sig' } },
      { type: 'text', text: 'yes' },
    ]);
    expect(answer.text).toBe('yes');
    expect(answer.usage_metadata).toEqual({
      input_tokens: 10,
      output_tokens: 6,
      total_tokens: 16,
      input_token_details: { cache_read: 4 },
      output_token_details: { reasoning: 2 },
    });
    await model.invoke([new HumanMessage('think'), answer, new HumanMessage('again')]);
    expect(chat.mock.calls[1]?.[0].messages[1]?.content).toEqual([
      { type: 'reasoning', text: 'hm', signature: 'sig' },
      { type: 'text', text: 'yes' },
    ]);
  });

  it('[2.1.10] streams reasoning blocks, then the text, and signs the reasoning last', async () => {
    const response: LlmChatResponse = {
      model: 'memory',
      message: {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'hm', signature: 'sig' },
          { type: 'text', text: 'yes' },
        ],
      },
      text: 'yes',
      toolCalls: [],
      finish: 'stop',
      usage: { inputTokens: 1, outputTokens: 2 },
    };
    vi.spyOn(llm, 'stream').mockImplementation(async function* () {
      await Promise.resolve();
      yield { type: 'reasoning', text: 'h' };
      yield { type: 'reasoning', text: 'm' };
      yield { type: 'text', text: 'yes' };
      yield { type: 'done', response };
    });
    const model = new LeyyoChatModel({ llm: 'mem' });
    let whole: AIMessageChunk | undefined;
    for await (const chunk of await model.stream('think')) {
      whole = whole === undefined ? chunk : whole.concat(chunk);
    }
    expect(whole?.content).toEqual([
      { type: 'reasoning', reasoning: 'hm', index: 0, extras: { signature: 'sig' } },
      { type: 'text', text: 'yes', index: 1 },
    ]);
    expect(whole?.text).toBe('yes');
  });
});

describe('[2.4] more shapes', () => {
  it('[2.4.1] takes system blocks, error results, Anthropic tool choices and tool_use blocks', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoChatModel();
    const named = new LeyyoChatModel({ llm: 'mem' });
    expect(() => model.llm).toThrow(DeveloperError);
    await named.bindTools([lookup], { tool_choice: { type: 'tool', name: 'lookup' } }).invoke([
      new SystemMessage({ content: [{ type: 'text', text: 'Be short.' }] }),
      new HumanMessage({
        content: [{ type: 'image', data: new Uint8Array([1, 2, 3]), mimeType: 'image/png' }],
      }),
      new AIMessage({
        content: [
          { type: 'reasoning', reasoning: 'hm' },
          { type: 'text', text: '' },
          { type: 'tool_use', id: 'c1', name: 'lookup', input: {} },
        ],
        tool_calls: [{ id: 'c1', name: 'lookup', args: { word: 'a' } }],
      }),
      new ToolMessage({ content: 'failed', tool_call_id: 'c1', status: 'error' }),
      new ToolMessage({ content: 'second', tool_call_id: 'c1', name: 'lookup' }),
    ]);
    const request = chat.mock.calls[0]?.[0];
    expect(request?.system).toBe('Be short.');
    expect(request?.toolChoice).toEqual({ name: 'lookup' });
    expect(request?.messages).toEqual([
      { role: 'user', content: [{ type: 'image', mediaType: 'image/png', data: 'AQID' }] },
      {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'hm' },
          { type: 'tool-call', id: 'c1', name: 'lookup', input: { word: 'a' } },
        ],
      },
      {
        role: 'tool',
        content: [
          { type: 'tool-result', id: 'c1', name: 'lookup', output: 'failed', isError: true },
          { type: 'tool-result', id: 'c1', name: 'lookup', output: 'second' },
        ],
      },
    ]);
  });

  it('[2.4.2] refuses other blocks, tool choices and invalid calls', async () => {
    const model = new LeyyoChatModel({ llm: 'mem' });
    expect(
      await refusedOf(model.bindTools([lookup], { tool_choice: { kind: 'x' } }).invoke('hi')),
    ).toBe('a tool choice of this shape');
    expect(
      await refusedOf(
        model.invoke([new HumanMessage({ content: [{ type: 'file', fileId: 'f' }] })]),
      ),
    ).toBe('an file without data or a URL (an id of the provider)');
    expect(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({ content: [{ type: 'thinking', thinking: 'x' }] }),
        ]),
      ),
    ).toBe('a thinking block in an AI message');
    expect(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({
            content: '',
            invalid_tool_calls: [{ id: 'c', name: 'lookup', args: '{', error: 'bad' }],
          }),
        ]),
      ),
    ).toBe('invalid tool calls');
    expect(
      await refusedOf(
        model.invoke([
          new SystemMessage({
            content: [{ type: 'image_url', image_url: 'data:image/png;base64,AA' }],
          }),
        ]),
      ),
    ).toBe('a image_url block in a system message');
    expect(await refusedOf(model.bindTools([{ type: 'web_search' }]).invoke('hi'))).toBe(
      'a web_search tool',
    );
  });
  it('[2.4.3] sends recordings of audio, input_audio and audio file blocks', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoChatModel({ llm: 'mem' });
    await model.invoke([
      new HumanMessage({
        content: [
          { type: 'text', text: 'hear' },
          { type: 'audio', data: 'UklGRg==', mimeType: 'audio/wav' },
          { type: 'audio', url: 'https://example.com/a.mp3', mimeType: 'audio/mpeg' },
          { type: 'input_audio', input_audio: { data: 'SUQz', format: 'mp3' } },
          { type: 'file', data: 'ZkxhQw==', mimeType: 'audio/flac' },
        ],
      }),
    ]);
    expect(chat.mock.calls[0]?.[0].messages[0]?.content).toEqual([
      { type: 'text', text: 'hear' },
      { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' },
      { type: 'audio', mediaType: 'audio/mpeg', url: 'https://example.com/a.mp3' },
      { type: 'audio', mediaType: 'audio/mpeg', data: 'SUQz' },
      { type: 'audio', mediaType: 'audio/flac', data: 'ZkxhQw==' },
    ]);
    expect(
      await refusedOf(
        model.invoke([new HumanMessage({ content: [{ type: 'audio', fileId: 'f' }] })]),
      ),
    ).toBe('an audio without data or a URL (an id of the provider)');
  });
});

describe('[2.2] embeddings', () => {
  it('[2.2.1] embeds documents and a query, with the dimensions', async () => {
    const embeddings = new LeyyoEmbeddings({ llm: 'mem' });
    const vectors = await embeddings.embedDocuments(['red apple', 'car']);
    expect(vectors).toHaveLength(2);
    expect(vectors[0]).toHaveLength(8);
    expect(await embeddings.embedQuery('red apple')).toEqual(vectors[0]);
    expect(await embeddings.embedDocuments([])).toEqual([]);
    const short = new LeyyoEmbeddings({ llm, model: 'memory-embed', dimensions: 4 });
    expect(await short.embedQuery('a b')).toHaveLength(4);
  });

  it('[2.2.2] lets the errors of the LLM through unchanged', async () => {
    const embeddings = new LeyyoEmbeddings({ llm: 'mem', model: 'unknown' });
    expect(await testTool.rejectionOf(embeddings.embedQuery('x'))).toBeInstanceOf(LlmRequestError);
    const empty = new LeyyoEmbeddings({ llm: 'mem' });
    expect(await testTool.rejectionOf(empty.embedQuery(''))).toBeInstanceOf(DeveloperError);
  });
});

describe('[2.3] cancellation', () => {
  it('[2.3.1] the signal reaches the LLM; LangChain fails with its own abort error first', async () => {
    const controller = new AbortController();
    const stream = vi.spyOn(llm, 'stream');
    const model = new LeyyoChatModel({ llm: 'mem' });
    const pieces: string[] = [];
    const streamed = async (): Promise<void> => {
      const stream = await model.stream('one two three four', { signal: controller.signal });
      for await (const chunk of stream) {
        pieces.push(chunk.text);
        controller.abort();
      }
    };
    const error = await testTool.rejectionOf(streamed());
    expect(pieces).toEqual(['one ']);
    expect((error as { readonly name?: unknown }).name).toBe('AbortError');
    expect(stream.mock.calls[0]?.[0].signal?.aborted).toBe(true);
    const aborted = new AbortController();
    aborted.abort();
    const direct = await testTool.rejectionOf(
      model._generate([new HumanMessage('hi')], { signal: aborted.signal }),
    );
    expect(direct).toBeInstanceOf(LlmCancelledError);
  });
});
