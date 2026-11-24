import { afterEach, beforeEach, describe, test, vi } from 'vitest';
import { strict as assert } from 'node:assert';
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
import { testMatch, testTool } from '@leyyo/core/testing';
import { LlmCancelledError, LlmRequestError, llms, type LlmChatResponse } from '@leyyo/llm';
import { LlmMemory } from '@leyyo/llm/testing';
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
  assert.ok(e instanceof DeveloperError);
  assert.equal(e.code, 'leyyo.llm.langchain.unsupported');
  const feature = String(e.params['feature']);
  // The way out of the case is in the message; the fix is the one of the key's page.
  assert.ok(e.message.startsWith(`A Leyyo LLM cannot take ${feature} of LangChain. `));
  assert.ok(String(e.params['fix']).startsWith('Leave the feature out of the call'));
  return feature;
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

describe('chat model', () => {
  test('[llm-t194] answers with the text, the finish reason and the usage', async () => {
    const model = new LeyyoChatModel({ llm: 'mem', maxTokens: 5, temperature: 0.5, topP: 0.9 });
    const answer = await model.invoke([
      new SystemMessage('Be short.'),
      new HumanMessage('hello there'),
    ]);
    assert.equal(answer.content, 'hello there');
    assert.equal(answer.response_metadata['finish_reason'], 'stop');
    assert.equal(answer.response_metadata['model_name'], 'memory');
    testMatch.same(answer.usage_metadata, { input_tokens: 4, output_tokens: 2, total_tokens: 6 });
    const prompt = llm.native.prompts[0];
    assert.equal(prompt?.system, 'Be short.');
    assert.equal(prompt.maxTokens, 5);
    assert.equal(prompt.temperature, 0.5);
    assert.equal(prompt.topP, 0.9);
  });

  test('[llm-t195] streams the text, then the usage and the finish reason', async () => {
    const model = new LeyyoChatModel({ llm, model: 'memory', stop: ['three'] });
    let whole: AIMessageChunk | undefined;
    const texts: string[] = [];
    for await (const chunk of await model.stream('one two three')) {
      texts.push(chunk.text);
      whole = whole === undefined ? chunk : whole.concat(chunk);
    }
    assert.equal(texts.join(''), 'one two ');
    assert.equal(whole?.response_metadata['finish_reason'], 'stop');
    assert.equal((whole.usage_metadata as UsageMetadata | undefined)?.output_tokens, 2);
    testMatch.same(llm.native.prompts[0]?.stop, ['three']);
  });

  test('[llm-t196] calls bound tools and sends their results back', async () => {
    const model = new LeyyoChatModel({ llm: 'mem' }).bindTools([lookup], { tool_choice: 'any' });
    const human = new HumanMessage('find it');
    const call = await model.invoke([human]);
    testMatch.same(
      call.tool_calls?.map((c) => [c.name, c.args]),
      [['lookup', { word: 'text' }]],
    );
    assert.equal(call.response_metadata['finish_reason'], 'tool-calls');
    assert.equal(llm.native.prompts[0]?.toolChoice, 'required');
    const result = new ToolMessage({
      content: 'found text',
      tool_call_id: call.tool_calls?.[0]?.id ?? '',
    });
    const plain = new LeyyoChatModel({ llm: 'mem' }).bindTools([lookup]);
    const answer = await plain.invoke([human, call, result]);
    assert.equal(answer.content, 'found text');
    testMatch.same(llm.native.prompts[1]?.messages[2], {
      role: 'tool',
      content: [
        { type: 'tool-result', id: call.tool_calls?.[0]?.id, name: 'lookup', output: 'found text' },
      ],
    });
  });

  test('[llm-t197] takes the tool choice by name and in the shape of OpenAI', async () => {
    const other = {
      type: 'function',
      function: { name: 'other', description: 'Other', parameters: { type: 'object' } },
    };
    const model = new LeyyoChatModel({ llm: 'mem' });
    const byName = await model.bindTools([lookup, other], { tool_choice: 'other' }).invoke('hi');
    assert.equal(byName.tool_calls?.[0]?.name, 'other');
    await model
      .bindTools([lookup, other], {
        tool_choice: { type: 'function', function: { name: 'lookup' } },
      })
      .invoke('hi');
    testMatch.same(llm.native.prompts[1]?.toolChoice, { name: 'lookup' });
    const none = await model.bindTools([lookup], { tool_choice: 'none' }).invoke('lookup');
    testMatch.same(none.tool_calls, []);
  });

  test('[llm-t198] gives structured output, with the raw message when asked', async () => {
    const schema = {
      title: 'city',
      type: 'object',
      properties: { name: { type: 'string' }, size: { type: 'number', minimum: 3 } },
      required: ['name', 'size'],
    };
    const model = new LeyyoChatModel({ llm: 'mem' });
    testMatch.same(await model.withStructuredOutput(schema).invoke('a city'), {
      name: 'text',
      size: 3,
    });
    assert.equal(llm.native.prompts[0]?.output?.name, 'city');
    const raw = await model.withStructuredOutput(schema, { includeRaw: true }).invoke('a city');
    testMatch.same(raw.parsed, { name: 'text', size: 3 });
    assert.equal(raw.raw.content, '{"name":"text","size":3}');
    const called = await model
      .withStructuredOutput(schema, { method: 'functionCalling', name: 'city' })
      .invoke('a city');
    testMatch.same(called, { name: 'text', size: 3 });
    testMatch.same(llm.native.prompts[2]?.toolChoice, { name: 'city' });
  });

  test('[llm-t199] sends images and files of the blocks LangChain has', async () => {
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
    testMatch.same(sent, [
      { type: 'text', text: 'look' },
      { type: 'image', mediaType: 'image/png', data: 'AQID' },
      { type: 'image', mediaType: 'image/jpeg', url: 'https://example.com/a.jpg' },
      { type: 'file', mediaType: 'application/pdf', name: 'a.pdf', data: 'AAAA' },
    ]);
  });

  test('[llm-t200] lets the errors of the LLM through unchanged', async () => {
    const unknown = new LeyyoChatModel({ llm: 'mem', model: 'unknown' });
    assert.ok((await testTool.rejectionOf(unknown.invoke('hi'))) instanceof LlmRequestError);
    const streamed = async (): Promise<void> => {
      for await (const chunk of await unknown.stream('hi')) {
        assert.equal(chunk, undefined);
      }
    };
    assert.ok((await testTool.rejectionOf(streamed())) instanceof LlmRequestError);
  });

  test('[llm-t201] refuses what a Leyyo request has no place for', async () => {
    const model = new LeyyoChatModel({ llm: 'mem' });
    assert.equal(
      await refusedOf(model.invoke([new HumanMessage('a'), new SystemMessage('late')])),
      'a system message after the first message',
    );
    assert.equal(
      await refusedOf(model.invoke([new ChatMessage('a', 'critic')])),
      'a generic message',
    );
    assert.equal(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({ content: '', tool_calls: [{ name: 'lookup', args: {} }] }),
        ]),
      ),
      'a call of the tool lookup without an id',
    );
    assert.equal(
      await refusedOf(
        model.invoke([new HumanMessage({ content: [{ type: 'video', data: 'AA' }] })]),
      ),
      'a video block in a human message',
    );
    assert.equal(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({ content: '', tool_calls: [{ id: 'c1', name: 'lookup', args: {} }] }),
          new ToolMessage({ content: 'x', tool_call_id: 'c2' }),
        ]),
      ),
      'the result of the unknown tool call c2',
    );
    assert.throws(() => new LeyyoChatModel().llm, DeveloperError);
  });

  test('[llm-t202] gives reasoning and sends it back with its signature', async () => {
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
    testMatch.same(chat.mock.calls[0]?.[0].reasoning, { effort: 'high' });
    testMatch.same(answer.content, [
      { type: 'reasoning', reasoning: 'hm', extras: { signature: 'sig' } },
      { type: 'text', text: 'yes' },
    ]);
    assert.equal(answer.text, 'yes');
    testMatch.same(answer.usage_metadata, {
      input_tokens: 10,
      output_tokens: 6,
      total_tokens: 16,
      input_token_details: { cache_read: 4 },
      output_token_details: { reasoning: 2 },
    });
    await model.invoke([new HumanMessage('think'), answer, new HumanMessage('again')]);
    testMatch.same(chat.mock.calls[1]?.[0].messages[1]?.content, [
      { type: 'reasoning', text: 'hm', signature: 'sig' },
      { type: 'text', text: 'yes' },
    ]);
  });

  test('[llm-t203] streams reasoning blocks, then the text, and signs the reasoning last', async () => {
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
    testMatch.same(whole?.content, [
      { type: 'reasoning', reasoning: 'hm', index: 0, extras: { signature: 'sig' } },
      { type: 'text', text: 'yes', index: 1 },
    ]);
    assert.equal(whole?.text, 'yes');
  });
});

describe('more shapes', () => {
  test('[llm-t204] takes system blocks, error results, Anthropic tool choices and tool_use blocks', async () => {
    const chat = vi.spyOn(llm, 'chat');
    const model = new LeyyoChatModel();
    const named = new LeyyoChatModel({ llm: 'mem' });
    assert.throws(() => model.llm, DeveloperError);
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
    assert.equal(request?.system, 'Be short.');
    testMatch.same(request.toolChoice, { name: 'lookup' });
    testMatch.same(request.messages, [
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

  test('[llm-t205] refuses other blocks, tool choices and invalid calls', async () => {
    const model = new LeyyoChatModel({ llm: 'mem' });
    assert.equal(
      await refusedOf(model.bindTools([lookup], { tool_choice: { kind: 'x' } }).invoke('hi')),
      'a tool choice of this shape',
    );
    assert.equal(
      await refusedOf(
        model.invoke([new HumanMessage({ content: [{ type: 'file', fileId: 'f' }] })]),
      ),
      'an file without data or a URL (an id of the provider)',
    );
    assert.equal(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({ content: [{ type: 'thinking', thinking: 'x' }] }),
        ]),
      ),
      'a thinking block in an AI message',
    );
    assert.equal(
      await refusedOf(
        model.invoke([
          new HumanMessage('a'),
          new AIMessage({
            content: '',
            invalid_tool_calls: [{ id: 'c', name: 'lookup', args: '{', error: 'bad' }],
          }),
        ]),
      ),
      'invalid tool calls',
    );
    assert.equal(
      await refusedOf(
        model.invoke([
          new SystemMessage({
            content: [{ type: 'image_url', image_url: 'data:image/png;base64,AA' }],
          }),
        ]),
      ),
      'a image_url block in a system message',
    );
    assert.equal(
      await refusedOf(model.bindTools([{ type: 'web_search' }]).invoke('hi')),
      'a web_search tool',
    );
  });
  test('[llm-t206] sends recordings of audio, input_audio and audio file blocks', async () => {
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
    testMatch.same(chat.mock.calls[0]?.[0].messages[0]?.content, [
      { type: 'text', text: 'hear' },
      { type: 'audio', mediaType: 'audio/wav', data: 'UklGRg==' },
      { type: 'audio', mediaType: 'audio/mpeg', url: 'https://example.com/a.mp3' },
      { type: 'audio', mediaType: 'audio/mpeg', data: 'SUQz' },
      { type: 'audio', mediaType: 'audio/flac', data: 'ZkxhQw==' },
    ]);
    assert.equal(
      await refusedOf(
        model.invoke([new HumanMessage({ content: [{ type: 'audio', fileId: 'f' }] })]),
      ),
      'an audio without data or a URL (an id of the provider)',
    );
  });
});

describe('embeddings', () => {
  test('[llm-t207] embeds documents and a query, with the dimensions', async () => {
    const embeddings = new LeyyoEmbeddings({ llm: 'mem' });
    const vectors = await embeddings.embedDocuments(['red apple', 'car']);
    assert.equal(vectors.length, 2);
    assert.equal(vectors[0]?.length, 8);
    testMatch.same(await embeddings.embedQuery('red apple'), vectors[0]);
    testMatch.same(await embeddings.embedDocuments([]), []);
    const short = new LeyyoEmbeddings({ llm, model: 'memory-embed', dimensions: 4 });
    assert.equal((await short.embedQuery('a b')).length, 4);
  });

  test('[llm-t208] lets the errors of the LLM through unchanged', async () => {
    const embeddings = new LeyyoEmbeddings({ llm: 'mem', model: 'unknown' });
    assert.ok((await testTool.rejectionOf(embeddings.embedQuery('x'))) instanceof LlmRequestError);
    const empty = new LeyyoEmbeddings({ llm: 'mem' });
    assert.ok((await testTool.rejectionOf(empty.embedQuery(''))) instanceof DeveloperError);
  });
});

describe('cancellation', () => {
  test('[llm-t209] the signal reaches the LLM; LangChain fails with its own abort error first', async () => {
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
    testMatch.same(pieces, ['one ']);
    assert.equal((error as { readonly name?: unknown }).name, 'AbortError');
    assert.equal(stream.mock.calls[0]?.[0].signal?.aborted, true);
    const aborted = new AbortController();
    aborted.abort();
    const direct = await testTool.rejectionOf(
      model._generate([new HumanMessage('hi')], { signal: aborted.signal }),
    );
    assert.ok(direct instanceof LlmCancelledError);
  });
});
