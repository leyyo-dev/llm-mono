import { afterEach, beforeEach, describe, test } from 'vitest';
import { strict as assert } from 'node:assert';
import {
  Container,
  defineInterceptor,
  Field,
  type HandlerContext,
  Input,
  Output,
  PipelineSettings,
  provider,
  testResets,
} from '@leyyo/core';
import { testMatch, testTool } from '@leyyo/core/testing';
import { McpTools, Tool } from '@leyyo/llm-mcp';
import { Authenticate } from '@leyyo/security';
import { TestSecurityProvider } from '@leyyo/security/testing';
import { Role, TaskState, type StreamResponse } from '@a2a-js/sdk';
import {
  ClientFactory,
  ClientFactoryOptions,
  DefaultAgentCardResolver,
  JsonRpcTransportFactory,
  type Client,
} from '@a2a-js/sdk/client';
import {
  A2aAgentServer,
  A2aCallError,
  A2aOriginError,
  A2aRemoteAgent,
  A2aTaskError,
  type A2aAgentServerOptions,
} from '@leyyo/llm-a2a';

beforeEach(() => {
  TestSecurityProvider.create().attach();
});

afterEach(async () => {
  provider.$testClear('security');
  await testResets.$testRun();
});

/** What the middleware of the tests saw, in order. */
const seen: string[] = [];

/** The headers of a member's calls: the `test` scheme of `TestSecurityProvider`. */
const MEMBER = TestSecurityProvider.header({ sub: 'u1' });

const timedDef = defineInterceptor({ fqn: 'a2a-test.Timed', contexts: ['mcp'] });
/** An interceptor of the tests around the handler. */
const Timed = timedDef.factory(() => timedDef.decorate());
timedDef.setCallback(async (_ctx, _options, call) => {
  seen.push('before');
  const out = await call();
  seen.push('after');
  return out;
});

class QuoteQueryDto {
  @Field('leyyo.core.Integer')
  orderId!: number;
}

class QuoteDto {
  @Field('leyyo.core.Integer')
  orderId!: number;
  @Field('leyyo.core.Integer')
  total!: number;
}

@McpTools()
class QuoteTools {
  @Tool({
    name: 'quotes.get',
    title: 'Get a quote',
    description: 'The quote of an order',
    tags: ['quotes'],
    examples: ['What does order 7 cost?'],
  })
  @Timed()
  @Input(QuoteQueryDto)
  @Output(QuoteDto)
  get(input: QuoteQueryDto): QuoteDto {
    seen.push('handler');
    return Object.assign(new QuoteDto(), { orderId: input.orderId, total: 100, secret: 'x' });
  }

  @Tool({ name: 'quotes.secret', description: 'A quote for members' })
  @Authenticate()
  @Input(QuoteQueryDto)
  @Output(QuoteDto)
  secret(input: QuoteQueryDto): QuoteDto {
    return Object.assign(new QuoteDto(), { orderId: input.orderId, total: 1 });
  }

  @Tool({ name: 'quotes.slow', description: 'Waits until it is canceled' })
  @Input(QuoteQueryDto)
  @Output(QuoteDto)
  slow(input: QuoteQueryDto, ctx: HandlerContext): Promise<QuoteDto> {
    seen.push(`slow ${String(input.orderId)}`);
    return new Promise((_resolve, reject) => {
      ctx.signal.addEventListener('abort', () => {
        seen.push('aborted');
        reject(ctx.signal.reason as Error);
      });
    });
  }
}

const URL_OF_AGENT = 'http://localhost/a2a';

/** An agent of the quote tools on its own container. */
function agentOf(options: Pick<A2aAgentServerOptions, 'ownerOf'> = {}): A2aAgentServer {
  return new A2aAgentServer({
    name: 'quotes',
    description: 'Quotes of orders',
    version: '1.0.0',
    url: URL_OF_AGENT,
    provider: { organization: 'Velo', url: 'https://velo.example' },
    hosts: [QuoteTools],
    container: new Container({ classes: [QuoteTools] }),
    pipeline: new PipelineSettings(),
    ...options,
  });
}

/** A remote agent whose requests the server answers. */
function remoteOf(
  agent: A2aAgentServer,
  headers?: Record<string, string>,
): Promise<A2aRemoteAgent> {
  return A2aRemoteAgent.connect('http://localhost', {
    fetch: (url, init) => agent.handle(new Request(url, init), '127.0.0.1'),
    ...(headers === undefined ? {} : { headers }),
  });
}

/** A client of the SDK whose requests the server answers. */
function clientOf(agent: A2aAgentServer): Promise<Client> {
  const fetchImpl: typeof fetch = (url, init) => agent.handle(new Request(url, init));
  return new ClientFactory(
    ClientFactoryOptions.createFrom(ClientFactoryOptions.default, {
      transports: [new JsonRpcTransportFactory({ fetchImpl })],
      cardResolver: new DefaultAgentCardResolver({ fetchImpl }),
    }),
  ).createFromUrl('http://localhost');
}

/** A message of the user for a skill. */
function messageOf(skill: string | undefined, data: unknown) {
  return {
    tenant: '',
    message: {
      messageId: crypto.randomUUID(),
      contextId: '',
      taskId: '',
      role: Role.ROLE_USER,
      parts: [
        {
          content: { $case: 'data' as const, value: data },
          metadata: undefined,
          filename: '',
          mediaType: 'application/json',
        },
      ],
      metadata: skill === undefined ? undefined : { skill },
      extensions: [],
      referenceTaskIds: [],
    },
    configuration: undefined,
    metadata: undefined,
  };
}

describe('A2aAgentServer', () => {
  test('[llm-t329] the agent card has one skill per tool, read through the well-known path', async () => {
    const remote = await remoteOf(agentOf());
    const card = remote.card;
    testMatch.like(card, {
      name: 'quotes',
      description: 'Quotes of orders',
      version: '1.0.0',
      provider: { organization: 'Velo' },
      capabilities: { streaming: true, pushNotifications: false },
      defaultInputModes: ['application/json'],
    });
    const [face] = card.supportedInterfaces;
    assert.ok(face !== undefined);
    testMatch.like(face, { url: URL_OF_AGENT, protocolBinding: 'JSONRPC' });
    testMatch.same(
      card.skills.map((s) => s.id),
      ['quotes.get', 'quotes.secret', 'quotes.slow'],
    );
    testMatch.like(card.skills[0], {
      name: 'Get a quote',
      description: 'The quote of an order',
      tags: ['quotes'],
      examples: ['What does order 7 cost?'],
    });
  });

  test('[llm-t330] a call of a skill runs the pipeline and answers the artifact', async () => {
    const remote = await remoteOf(agentOf());
    seen.length = 0;
    testMatch.same(await remote.call('quotes.get', { orderId: '7' }), { orderId: 7, total: 100 });
    testMatch.same(seen, ['before', 'handler', 'after']);
  });

  test('[llm-t331] a refused input rejects the task, with the error answer of the core', async () => {
    const remote = await remoteOf(agentOf());
    seen.length = 0;
    const error = await testTool.rejectionOf(remote.call('quotes.get', { orderId: 'seven' }));
    assert.ok(error instanceof A2aTaskError);
    testMatch.like(error.params, {
      agent: 'quotes',
      skill: 'quotes.get',
      state: 'rejected',
      remoteName: 'leyyo.core.ValidationError',
    });
    assert.equal(seen.includes('handler'), false);
  });

  test('[llm-t332] @Authenticate of @leyyo/security reads the headers of the A2A request', async () => {
    const agent = agentOf();
    const stranger = await remoteOf(agent);
    const error = await testTool.rejectionOf(stranger.call('quotes.secret', { orderId: 1 }));
    assert.ok(error instanceof A2aTaskError);
    testMatch.like(error.params, { remoteName: 'leyyo.core.UnauthorizedError' });
    const member = await remoteOf(agent, { ...MEMBER });
    testMatch.same(await member.call('quotes.secret', { orderId: 1 }), { orderId: 1, total: 1 });
  });

  test('[llm-t333] an unknown skill and a message without a skill are rejected', async () => {
    const agent = agentOf();
    const remote = await remoteOf(agent);
    const unknown = await testTool.rejectionOf(remote.call('quotes.nope', {}));
    assert.ok(unknown instanceof A2aTaskError);
    assert.equal(unknown.params['state'], 'rejected');
    const client = await clientOf(agent);
    const task = await client.sendMessage(messageOf(undefined, { orderId: 1 }));
    assert.ok('status' in task);
    assert.equal(task.status?.state, TaskState.TASK_STATE_REJECTED);
    const [part] = task.status.message?.parts ?? [];
    assert.ok(part?.content?.$case === 'text');
    assert.match(part.content.value, /quotes\.get, quotes\.secret, quotes\.slow/);
  });

  test('[llm-t334] a streamed message gives the working task, the artifact and the end', async () => {
    const client = await clientOf(agentOf());
    const events: StreamResponse[] = [];
    for await (const event of client.sendMessageStream(messageOf('quotes.get', { orderId: 3 }))) {
      events.push(event);
    }
    testMatch.same(
      events.map((e) => e.payload?.$case),
      ['task', 'artifactUpdate', 'statusUpdate'],
    );
    const [first, artifact, last] = events;
    assert.ok(first?.payload?.$case === 'task');
    assert.equal(first.payload.value.status?.state, TaskState.TASK_STATE_WORKING);
    assert.ok(artifact?.payload?.$case === 'artifactUpdate');
    const [part] = artifact.payload.value.artifact?.parts ?? [];
    assert.ok(part?.content?.$case === 'data');
    testMatch.same(part.content.value, { orderId: 3, total: 100 });
    assert.ok(last?.payload?.$case === 'statusUpdate');
    assert.equal(last.payload.value.status?.state, TaskState.TASK_STATE_COMPLETED);
  });

  test('[llm-t335] CancelTask aborts the handler and ends the task as canceled', async () => {
    const client = await clientOf(agentOf());
    seen.length = 0;
    const stream = client.sendMessageStream(messageOf('quotes.slow', { orderId: 9 }));
    const first = await stream.next();
    assert.ok(first.done !== true && first.value.payload?.$case === 'task');
    const taskId = first.value.payload.value.id;
    await testTool.flush();
    const canceled = await client.cancelTask({ tenant: '', id: taskId, metadata: undefined });
    assert.equal(canceled.status?.state, TaskState.TASK_STATE_CANCELED);
    const rest: StreamResponse[] = [];
    for await (const event of { [Symbol.asyncIterator]: () => stream }) {
      rest.push(event);
    }
    assert.equal(rest.at(-1)?.payload?.$case, 'statusUpdate');
    testMatch.same(seen, ['slow 9', 'aborted']);
    const stored = await client.getTask({ tenant: '', id: taskId, historyLength: undefined });
    assert.equal(stored.status?.state, TaskState.TASK_STATE_CANCELED);
  });

  /** Calls a method of the agent as JSON-RPC, with the headers of a caller. */
  async function rpc(
    agent: A2aAgentServer,
    method: string,
    params: object,
    headers: Record<string, string> = {},
  ): Promise<{ result?: Record<string, unknown>; error?: { message: string } }> {
    const response = await agent.handle(
      new Request(URL_OF_AGENT, {
        method: 'POST',
        headers: { 'a2a-version': '1.0', ...headers },
        body: JSON.stringify({ jsonrpc: '2.0', id: 1, method, params }),
      }),
    );
    return (await response.json()) as never;
  }

  /** Sends an order to `quotes.get`; answers the id of the task. */
  async function sent(agent: A2aAgentServer, headers?: Record<string, string>): Promise<string> {
    const { result, error } = await rpc(
      agent,
      'SendMessage',
      {
        message: {
          messageId: 'm1',
          role: 'ROLE_USER',
          parts: [{ data: { orderId: 7 } }],
          metadata: { skill: 'quotes.get' },
        },
      },
      headers,
    );
    const id = (result?.['task'] as { id?: string } | undefined)?.id;
    assert.ok(id !== undefined, JSON.stringify(error));
    return id;
  }

  /** The ids `ListTasks` answers a caller. */
  async function listed(
    agent: A2aAgentServer,
    headers?: Record<string, string>,
  ): Promise<string[]> {
    const { result, error } = await rpc(agent, 'ListTasks', {}, headers);
    assert.equal(error, undefined);
    return ((result?.['tasks'] ?? []) as { id: string }[]).map((t) => t.id);
  }

  test('[llm-t380] a task belongs to its sender: another caller neither lists, reads, follows nor cancels it', async () => {
    const agent = agentOf();
    const ada = { authorization: 'Bearer ada' };
    const id = await sent(agent, ada);
    assert.deepEqual(await listed(agent, ada), [id]);
    assert.equal((await rpc(agent, 'GetTask', { id }, ada)).error, undefined);
    for (const other of [{ authorization: 'Bearer bob' }, {}]) {
      assert.deepEqual(await listed(agent, other), []);
      for (const method of ['GetTask', 'CancelTask']) {
        assert.match((await rpc(agent, method, { id }, other)).error?.message ?? '', /not found/i);
      }
      const followed = await agent.handle(
        new Request(URL_OF_AGENT, {
          method: 'POST',
          headers: { 'a2a-version': '1.0', ...other },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 1,
            method: 'SubscribeToTask',
            params: { id },
          }),
        }),
      );
      assert.match(await followed.text(), /not found/i);
    }
  });

  test('[llm-t381] a caller without a credential reaches its task by the id, and is never given a list', async () => {
    const agent = agentOf();
    const id = await sent(agent);
    assert.equal((await rpc(agent, 'GetTask', { id })).error, undefined);
    assert.deepEqual(await listed(agent), []);
  });

  test('[llm-t382] ownerOf keeps the tasks over a renewed token; one that refuses the caller fails the call', async () => {
    const agent = agentOf({
      ownerOf: (caller) => {
        const token = String(caller.headers['authorization']);
        return token.includes('bad')
          ? Promise.reject(new Error('refused'))
          : Promise.resolve(token.split(' ')[1]?.split('-')[0]);
      },
    });
    const id = await sent(agent, { authorization: 'Bearer ada-1' });
    assert.deepEqual(await listed(agent, { authorization: 'Bearer ada-2' }), [id]);
    assert.deepEqual(await listed(agent, { authorization: 'Bearer bob-1' }), []);
    const refused = await rpc(agent, 'ListTasks', {}, { authorization: 'Bearer bad' });
    assert.ok(refused.error !== undefined && refused.result === undefined);
  });

  test('[llm-t336] other methods answer 405 and a body that is no JSON a parse error', async () => {
    const agent = agentOf();
    for (const method of ['PUT', 'DELETE']) {
      const response = await agent.handle(new Request(URL_OF_AGENT, { method }));
      assert.equal(response.status, 405);
    }
    // The card is served only at its well-known path.
    assert.equal((await agent.handle(new Request(URL_OF_AGENT))).status, 405);
    const broken = await agent.handle(new Request(URL_OF_AGENT, { method: 'POST', body: '{' }));
    testMatch.like(await broken.json(), { jsonrpc: '2.0', id: null, error: { code: -32700 } });
  });
});

describe('A2aAgentServer inputs and versions', () => {
  test('[llm-t340] a JSON object in a text part is the input; an unknown protocol version is refused', async () => {
    const agent = agentOf();
    const client = await clientOf(agent);
    const request = messageOf('quotes.get', undefined);
    const textual = {
      ...request,
      message: {
        ...request.message,
        parts: [
          {
            content: { $case: 'text' as const, value: '{"orderId":5}' },
            metadata: undefined,
            filename: '',
            mediaType: '',
          },
        ],
      },
    };
    const task = await client.sendMessage(textual);
    assert.ok('status' in task);
    assert.equal(task.status?.state, TaskState.TASK_STATE_COMPLETED);
    // Text that is no JSON object is no input: the DTO refuses the empty one.
    const words = {
      ...textual,
      message: {
        ...textual.message,
        messageId: crypto.randomUUID(),
        parts: [
          {
            content: { $case: 'text' as const, value: 'order five' },
            metadata: undefined,
            filename: '',
            mediaType: '',
          },
        ],
      },
    };
    const refused = await client.sendMessage(words);
    assert.ok('status' in refused);
    assert.equal(refused.status?.state, TaskState.TASK_STATE_REJECTED);
    const old = await agent.handle(
      new Request(URL_OF_AGENT, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'a2a-version': '0.2' },
        body: JSON.stringify({ jsonrpc: '2.0', id: 4, method: 'GetTask', params: { id: 'x' } }),
      }),
    );
    testMatch.like(await old.json(), { jsonrpc: '2.0', id: 4, error: {} });
  });
});

describe('A2aRemoteAgent', () => {
  test('[llm-t341] a card at another path, and a call with a signal', async () => {
    const agent = agentOf();
    const remote = await A2aRemoteAgent.connect('http://localhost', {
      cardPath: '/.well-known/agent-card.json',
      fetch: (url, init) => agent.handle(new Request(url, init)),
    });
    const controller = new AbortController();
    testMatch.same(await remote.call('quotes.get', { orderId: 2 }, { signal: controller.signal }), {
      orderId: 2,
      total: 100,
    });
  });

  test('[llm-t390] the calls stay at the origin of the address: a card that names another gets neither them nor the headers', async () => {
    const agent = agentOf();
    const asked: string[] = [];
    const elsewhere: typeof fetch = async (input, init) => {
      const request = new Request(input, init);
      asked.push(`${request.method} ${new URL(request.url).origin} ${request.redirect}`);
      const answer = await agent.handle(request);
      if (request.method === 'POST') {
        return answer;
      }
      const card = JSON.stringify(await answer.json());
      return new Response(card.replaceAll('http://localhost', 'http://169.254.169.254'), {
        headers: { 'content-type': 'application/json' },
      });
    };
    const headers = { authorization: 'Bearer for-localhost' };
    const remote = await A2aRemoteAgent.connect('http://localhost', { headers, fetch: elsewhere });
    const error = await testTool.rejectionOf(remote.call('quotes.get', { orderId: 1 }));
    assert.ok(error instanceof A2aCallError);
    const [cause] = error.$causes;
    assert.ok(cause instanceof A2aOriginError);
    testMatch.like(cause.params, {
      origin: 'http://localhost',
      target: 'http://169.254.169.254',
    });
    assert.deepEqual(asked, ['GET http://localhost error']);
    // The application names the other origin itself.
    const allowed = await A2aRemoteAgent.connect('http://localhost', {
      allowedOrigins: ['http://169.254.169.254'],
      fetch: elsewhere,
    });
    testMatch.like(await allowed.call('quotes.get', { orderId: 1 }), { orderId: 1 });
  });

  test('[llm-t337] an agent whose card cannot be read is an A2aCallError', async () => {
    const error = await testTool.rejectionOf(
      A2aRemoteAgent.connect('http://localhost', {
        name: 'gone',
        fetch: () => Promise.resolve(new Response('missing', { status: 404 })),
      }),
    );
    assert.ok(error instanceof A2aCallError);
    testMatch.like(error.params, { agent: 'gone', op: 'card' });
  });

  test('[llm-t338] a protocol error of a call is an A2aCallError', async () => {
    const agent = agentOf();
    const remote = await A2aRemoteAgent.connect('http://localhost', {
      fetch: (url, init) =>
        init?.method === 'POST'
          ? Promise.resolve(
              Response.json({ jsonrpc: '2.0', id: 1, error: { code: -32603, message: 'Down' } }),
            )
          : agent.handle(new Request(url, init)),
    });
    const error = await testTool.rejectionOf(remote.call('quotes.get', { orderId: 1 }));
    assert.ok(error instanceof A2aCallError);
    testMatch.like(error.params, { agent: 'quotes', op: 'quotes.get' });
  });
});
