import { afterEach, beforeEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import {
  Container,
  defineInterceptor,
  type DeveloperError,
  Field,
  Input,
  NoInput,
  Output,
  PipelineSettings,
  provider,
  RawInput,
  RawOutput,
  testResets,
} from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { HTTP_REQUEST, Post } from '@leyyo/common-http';
import { Controller, httpServer, MemoryHttpProvider } from '@leyyo/server';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { WebStandardStreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js';
import type { CallToolResult } from '@modelcontextprotocol/sdk/types.js';
import { randomUUID } from 'node:crypto';
import { Authenticate } from '@leyyo/security';
import { TestSecurityProvider } from '@leyyo/security/testing';
import { McpTools, McpToolServer, Tool } from '@leyyo/llm-mcp';

beforeEach(() => {
  TestSecurityProvider.create().attach();
});

afterEach(async () => {
  httpServer.$testReset();
  provider.$testClear('http-server');
  provider.$testClear('security');
  await testResets.$testRun();
});

/** What the middleware of the tests saw, in order. */
const seen: string[] = [];

/** The headers of a member's calls: the `test` scheme of `TestSecurityProvider`. */
const MEMBER = TestSecurityProvider.header({ sub: 'u1' });

const timedDef = defineInterceptor({ fqn: 'mcp-test.Timed', contexts: ['mcp'] });
/** An interceptor of the tests around the handler. */
const Timed = timedDef.factory(() => timedDef.decorate());
timedDef.setCallback(async (_ctx, _options, call) => {
  seen.push('before');
  const out = await call();
  seen.push('after');
  return out;
});

class AddressDto {
  @Field('leyyo.core.PlainText')
  city!: string;
}

class OrderQueryDto {
  @Field('leyyo.core.Integer')
  orderId!: number;
  @Field(AddressDto)
  address!: AddressDto;
}

class OrderDto {
  @Field('leyyo.core.Integer')
  orderId!: number;
  @Field('leyyo.core.PlainText')
  city!: string;
}

@McpTools()
class OrderTools {
  @Tool({
    name: 'orders.find',
    title: 'Find an order',
    description: 'The order of an id',
    hints: { readOnly: true },
  })
  @Timed()
  @Input(OrderQueryDto)
  @Output(OrderDto)
  find(input: OrderQueryDto): OrderDto {
    seen.push('handler');
    // A field the output does not declare is dropped by the output pipeline.
    return Object.assign(new OrderDto(), {
      orderId: input.orderId,
      city: input.address.city,
      secret: 'x',
    });
  }

  @Tool({ description: 'The number of orders' })
  @Authenticate()
  @NoInput()
  @Output('leyyo.core.Integer')
  count(): number {
    seen.push('count');
    return 3;
  }
}

@McpTools()
class FeedTools {
  @Tool({ description: 'The latest orders' })
  @NoInput()
  @Output(OrderDto)
  async *latest(): AsyncIterable<OrderDto> {
    await Promise.resolve();
    for (const orderId of [1, 2]) {
      yield Object.assign(new OrderDto(), { orderId, city: 'Izmir' });
    }
  }

  @Tool({ description: 'Forgets the cache' })
  @NoInput()
  @Output('undefined')
  forget(): undefined {
    seen.push('forget');
    return undefined;
  }
}

/** A server of the order tools on its own container. */
function serverOf(hosts: McpToolServer['tools'][number]['host'][] = [OrderTools]): McpToolServer {
  return new McpToolServer({
    name: 'orders',
    version: '1.0.0',
    instructions: 'Find orders.',
    hosts,
    container: new Container({ classes: hosts }),
    pipeline: new PipelineSettings(),
  });
}

/** An SDK client over Streamable HTTP, its requests answered by `handle` of the server. */
async function clientOf(mcp: McpToolServer, headers: Record<string, string> = {}): Promise<Client> {
  const client = new Client({ name: 'test', version: '1.0.0' });
  await client.connect(
    new StreamableHTTPClientTransport(new URL('http://localhost/mcp'), {
      requestInit: { headers },
      fetch: (url, init) => mcp.handle(new Request(url, init), '127.0.0.1'),
    }),
  );
  return client;
}

/** The text of the first content of a tool result. */
function textOf(result: CallToolResult): string {
  const [first] = result.content;
  assert.ok(first?.type === 'text');
  return first.text;
}

describe('McpToolServer', () => {
  test('[llm-t316] tools/list gives each tool with the input and output schema of its DTOs', async () => {
    const client = await clientOf(serverOf());
    assert.equal(client.getInstructions(), 'Find orders.');
    testMatch.like(client.getServerVersion(), { name: 'orders', version: '1.0.0' });
    const { tools } = await client.listTools();
    testMatch.same(
      tools.map((t) => t.name),
      ['orders.find', 'count'],
    );
    const [find, count] = tools;
    assert.ok(find !== undefined && count !== undefined);
    testMatch.like(find, {
      title: 'Find an order',
      description: 'The order of an id',
      annotations: { title: 'Find an order', readOnlyHint: true },
      inputSchema: {
        type: 'object',
        required: ['orderId', 'address'],
        properties: { orderId: { type: 'integer' } },
      },
      outputSchema: { type: 'object', properties: { orderId: { type: 'integer' } } },
    });
    // The nested class is a definition the root refers to.
    const address = (find.inputSchema.properties as Record<string, { $ref?: string }>)['address'];
    const ref = address?.$ref ?? '';
    const defs = find.inputSchema['$defs'] as Record<string, unknown>;
    assert.ok(ref.startsWith('#/$defs/'));
    testMatch.like(defs[ref.slice('#/$defs/'.length)], {
      type: 'object',
      properties: { city: { type: 'string' } },
    });
    // A tool without input takes an empty object; an output that is no object has no schema.
    testMatch.same(count.inputSchema, { type: 'object' });
    assert.equal(count.outputSchema, undefined);
    await client.close();
  });

  test('[llm-t317] tools/call runs the pipeline: cast input, interceptor, whitelisted output', async () => {
    const client = await clientOf(serverOf());
    seen.length = 0;
    const result = (await client.callTool({
      name: 'orders.find',
      arguments: { orderId: '7', address: { city: 'Izmir' } },
    })) as CallToolResult;
    assert.equal(result.isError, undefined);
    testMatch.same(result.structuredContent, { orderId: 7, city: 'Izmir' });
    testMatch.same(JSON.parse(textOf(result)), { orderId: 7, city: 'Izmir' });
    testMatch.same(seen, ['before', 'handler', 'after']);
    await client.close();
  });

  test('[llm-t318] an input the DTO refuses answers an error result, and the handler never runs', async () => {
    const client = await clientOf(serverOf());
    seen.length = 0;
    const result = (await client.callTool({
      name: 'orders.find',
      arguments: { orderId: 'seven' },
    })) as CallToolResult;
    assert.equal(result.isError, true);
    testMatch.like(JSON.parse(textOf(result)), { name: 'leyyo.core.ValidationError' });
    assert.equal(seen.includes('handler'), false);
    await client.close();
  });

  test('[llm-t319] @Authenticate of @leyyo/security reads the headers of the MCP request', async () => {
    const mcp = serverOf();
    const stranger = await clientOf(mcp);
    seen.length = 0;
    const refused = (await stranger.callTool({ name: 'count', arguments: {} })) as CallToolResult;
    assert.equal(refused.isError, true);
    testMatch.like(JSON.parse(textOf(refused)), { name: 'leyyo.core.UnauthorizedError' });
    testMatch.same(seen, []);
    const member = await clientOf(mcp, { ...MEMBER });
    const counted = (await member.callTool({ name: 'count' })) as CallToolResult;
    assert.equal(textOf(counted), '3');
    assert.equal(counted.structuredContent, undefined);
    testMatch.same(seen, ['count']);
    await stranger.close();
    await member.close();
  });

  test('[llm-t320] an unknown tool is a protocol error; GET and DELETE answer 405', async () => {
    const mcp = serverOf();
    const client = await clientOf(mcp);
    const error = await testTool.rejectionOf(client.callTool({ name: 'nope' }));
    assert.match(String((error as { message?: unknown }).message), /Unknown tool: nope/);
    await client.close();
    for (const method of ['GET', 'DELETE']) {
      const response = await mcp.handle(new Request('http://localhost/mcp', { method }));
      assert.equal(response.status, 405);
      assert.equal(response.headers.get('allow'), 'POST');
    }
  });

  test('[llm-t321] connect serves any transport of the SDK, with the caller it is given', async () => {
    const [serverSide, clientSide] = InMemoryTransport.createLinkedPair();
    const server = await serverOf().connect(serverSide, {
      headers: MEMBER,
      query: {},
    });
    const client = new Client({ name: 'test', version: '1.0.0' });
    await client.connect(clientSide);
    const counted = (await client.callTool({ name: 'count' })) as CallToolResult;
    assert.equal(textOf(counted), '3');
    await client.close();
    await server.close();
  });

  test('[llm-t322] a tool server refuses a class without @McpTools, two tools of one name and an input that is no object', () => {
    class Plain {
      readonly isPlain = true;
    }
    const codeOf = (mcp: McpToolServer): string =>
      (testTool.errorOf(() => mcp.tools) as DeveloperError).code;
    assert.equal(codeOf(serverOf([Plain])), 'leyyo.llm.mcp.not-a-tool-host');

    @McpTools()
    class Twins {
      @Tool({ name: 'orders.find' })
      @NoInput()
      @Output('leyyo.core.Integer')
      other(): number {
        return 1;
      }
    }
    assert.equal(codeOf(serverOf([OrderTools, Twins])), 'leyyo.llm.mcp.duplicate-tool');

    @McpTools()
    class Scalar {
      @Tool()
      @Input('leyyo.core.Integer')
      @Output('leyyo.core.Integer')
      twice(input: number): number {
        return input * 2;
      }
    }
    assert.equal(codeOf(serverOf([Scalar])), 'leyyo.llm.mcp.input-not-object');
  });

  test('[llm-t323] @Tool refuses a name MCP does not allow', () => {
    const error = testTool.errorOf(() => {
      @McpTools()
      class Spaced {
        @Tool({ name: 'find order' })
        @NoInput()
        @Output('leyyo.core.Integer')
        find(): number {
          return 1;
        }
      }
      return Spaced;
    }) as DeveloperError;
    assert.equal(error.code, 'leyyo.llm.mcp.invalid-tool-name');
  });

  test('[llm-t324] answer serves the tools from a route of @leyyo/server, with the route caller', async () => {
    const mcp = serverOf();

    @Controller({ path: '/mcp' })
    class McpController {
      @Post()
      @RawInput()
      @RawOutput()
      handle(_body: unknown, ctx: Parameters<McpToolServer['answer']>[0]): Promise<unknown> {
        assert.ok(ctx.find(HTTP_REQUEST) !== undefined);
        return mcp.answer(ctx);
      }
    }

    const memory = MemoryHttpProvider.create().attach();
    httpServer.mount({ controllers: [McpController] });
    const headers = {
      'content-type': 'application/json',
      accept: 'application/json, text/event-stream',
      ...MEMBER,
    };
    const reply = await memory.inject({
      method: 'POST',
      path: '/mcp',
      headers,
      body: { jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'count' } },
    });
    assert.equal(reply.status, 200);
    testMatch.like(reply.body, {
      jsonrpc: '2.0',
      id: 1,
      result: { content: [{ type: 'text', text: '3' }] },
    });
    // A notification has no answer: 202 and no body.
    const accepted = await memory.inject({
      method: 'POST',
      path: '/mcp',
      headers,
      body: { jsonrpc: '2.0', method: 'notifications/initialized' },
    });
    assert.equal(accepted.status, 202);
    assert.equal(accepted.body, undefined);
  });

  test('[llm-t327] a streamed result is sent as one array; a result without a value has no content', async () => {
    const client = await clientOf(serverOf([FeedTools]));
    const latest = (await client.callTool({ name: 'latest' })) as CallToolResult;
    testMatch.same(JSON.parse(textOf(latest)), [
      { orderId: 1, city: 'Izmir' },
      { orderId: 2, city: 'Izmir' },
    ]);
    // An array is no object: no structured content, though the output type has a schema.
    assert.equal(latest.structuredContent, undefined);
    seen.length = 0;
    const forgotten = (await client.callTool({ name: 'forget' })) as CallToolResult;
    testMatch.same(forgotten.content, []);
    testMatch.same(seen, ['forget']);
    await client.close();
  });

  test('[llm-t328] connect on a transport of sessions takes the headers of each request', async () => {
    const transport = new WebStandardStreamableHTTPServerTransport({
      sessionIdGenerator: () => randomUUID(),
      enableJsonResponse: true,
    });
    const server = await serverOf().connect(transport);
    const client = new Client({ name: 'test', version: '1.0.0' });
    await client.connect(
      new StreamableHTTPClientTransport(new URL('http://localhost/mcp'), {
        requestInit: { headers: { ...MEMBER } },
        fetch: (url, init) => transport.handleRequest(new Request(url, init)),
      }),
    );
    const counted = (await client.callTool({ name: 'count' })) as CallToolResult;
    assert.equal(textOf(counted), '3');
    await client.close();
    await server.close();
  });
});
