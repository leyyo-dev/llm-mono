import type { AnyClass, CallRequest, Container, PipelineSettings } from '@leyyo/core';
import { ToolSet, type McpServedTool } from '@leyyo/llm-mcp';
import {
  A2A_PROTOCOL_VERSION,
  A2A_VERSION_HEADER,
  AGENT_CARD_PATH,
  formatSSEErrorEvent,
  formatSSEEvent,
  Role,
  SSE_HEADERS,
  TaskState,
  type AgentCard,
  type AgentProvider,
  type AgentSkill,
  type ListTasksRequest,
  type ListTasksResponse,
  type Message,
  type SecurityRequirement,
  type SecurityScheme,
  type Task,
} from '@a2a-js/sdk';
import {
  AgentEvent,
  DefaultRequestHandler,
  InMemoryTaskStore,
  JsonRpcTransportHandler,
  ServerCallContext,
  validateVersion,
  type AgentExecutor,
  type ExecutionEventBus,
  type RequestContext,
  type TaskStore,
  type User,
} from '@a2a-js/sdk/server';
import { createHash, randomUUID } from 'node:crypto';
import { a2aParts, JSON_MEDIA_TYPE } from './parts.ts';

/** Options of an `A2aAgentServer`. */
export interface A2aAgentServerOptions {
  /** The name of the agent, for people and other agents. */
  readonly name: string;
  /** What the agent does. */
  readonly description: string;
  /** The version of the agent. */
  readonly version: string;
  /** The absolute address of the agent's JSON-RPC endpoint, written into its card. */
  readonly url: string;
  /** Who runs the agent. */
  readonly provider?: AgentProvider;
  /** Where its documentation is. */
  readonly documentationUrl?: string;
  /** How a client authenticates (the card's `securitySchemes`), by name. */
  readonly securitySchemes?: Readonly<Record<string, SecurityScheme>>;
  /** Which schemes a client uses (the card's `securityRequirements`). */
  readonly securityRequirements?: readonly SecurityRequirement[];
  /** The `@McpTools` classes whose `@Tool` methods are its skills. */
  readonly hosts: readonly AnyClass[];
  /** Where the host instances come from; the global container by default. */
  readonly container?: Container;
  /** The application-wide middleware; the global `pipeline` of `@leyyo/core` by default. */
  readonly pipeline?: PipelineSettings;
  /**
   * Where the tasks are kept; in memory by default (one process). It keeps the tasks of one owner
   * (`context.user.userName`, see `ownerOf`) apart from another's.
   */
  readonly taskStore?: TaskStore;
  /**
   * Who a request comes from (the subject of its verified token, a tenant): a caller lists, reads,
   * follows and cancels the tasks of its own owner only. By default the owner is the credential
   * itself (a digest of the `Authorization` header), so a renewed token is a new owner; give a
   * function that answers the subject to keep the tasks over a renewal. It must verify what it
   * reads: an unverified claim or header is an owner anyone can take. `undefined` is a caller
   * without an owner: its tasks are reached by their id only, never listed.
   */
  readonly ownerOf?: (caller: CallRequest) => string | undefined | Promise<string | undefined>;
}

/** The key of the caller in the state of a call context of the SDK. */
const CALLER_KEY = 'leyyo.llm.a2a.caller';

/** The caller of a call without one. */
const NO_CALLER: CallRequest = { headers: {}, query: {} };

/** The caller of a request as the SDK knows it: the owner its tasks are kept under. */
class Owner implements User {
  readonly isAuthenticated = true;

  constructor(readonly userName: string) {}
}

/** The owner of the callers that have none; no digest and, by its space, no usual subject. */
const NO_OWNER: User = { isAuthenticated: false, userName: 'no owner' };

/**
 * The task store of the agent, asked for no list by a caller without an owner: such callers share
 * one place, where the id of a task (random, told to its sender only) is what opens it.
 */
class OwnedTaskStore implements TaskStore {
  constructor(private readonly _store: TaskStore) {}

  save(task: Task, context: ServerCallContext): Promise<void> {
    return this._store.save(task, context);
  }

  load(taskId: string, context: ServerCallContext): Promise<Task | undefined> {
    return this._store.load(taskId, context);
  }

  list(params: ListTasksRequest, context: ServerCallContext): Promise<ListTasksResponse> {
    return context.user?.isAuthenticated === true
      ? this._store.list(params, context)
      : Promise.resolve({
          tasks: [],
          nextPageToken: '',
          pageSize: params.pageSize ?? 0,
          totalSize: 0,
        });
  }
}

/** A task that runs: what cancels it and the context it belongs to. */
interface Running {
  readonly controller: AbortController;
  readonly contextId: string;
}

/**
 * Serves `@Tool` methods as the skills of an A2A agent (Agent2Agent protocol, JSON-RPC binding,
 * on `@a2a-js/sdk`). `GET .../.well-known/agent-card.json` answers the agent card, one skill per
 * tool; `POST` takes the JSON-RPC calls (`SendMessage`, `SendStreamingMessage` as server-sent
 * events, `GetTask`, `CancelTask`, ...).
 *
 * A message names its skill in `metadata.skill` (an agent of one skill needs none) and carries the
 * input as a data part (or as a JSON object in a text part). The task runs the handler's whole
 * pipeline as the caller of the HTTP request: the request checks (security), the input pipeline,
 * the input checks, the interceptors and the output pipeline. It completes with the result as a
 * data artifact; a refusal (4xx) rejects it and any other error fails it, with the error answer
 * of the core as a data part of the status message. `CancelTask` aborts the handler's signal.
 * A task belongs to its sender (`ownerOf`): to any other caller it does not exist.
 * @see A2A 1.0
 */
export class A2aAgentServer {
  private readonly _options: A2aAgentServerOptions;
  private readonly _set: ToolSet;
  private readonly _running = new Map<string, Running>();
  private _transport: JsonRpcTransportHandler | undefined;
  private _card: AgentCard | undefined;

  constructor(options: A2aAgentServerOptions) {
    this._options = options;
    this._set = new ToolSet(options);
  }

  /**
   * The agent card: one skill per tool, its id the tool's name.
   * @throws {DeveloperError} the errors of `ToolSet.tools`, at the first use.
   */
  get card(): AgentCard {
    this._card ??= this._cardOf();
    return this._card;
  }

  /**
   * Answers a request: the agent card on `GET` of a path ending in `/.well-known/agent-card.json`,
   * the JSON-RPC calls on `POST`; 405 otherwise. The headers of the request are the headers of
   * the tool calls (`CALL_REQUEST`); `peer` is the address of the connection.
   */
  async handle(request: Request, peer?: string): Promise<Response> {
    if (request.method === 'GET' && new URL(request.url).pathname.endsWith(`/${AGENT_CARD_PATH}`)) {
      return Response.json(this.card);
    }
    if (request.method !== 'POST') {
      return new Response(null, { status: 405, headers: { allow: 'GET, POST' } });
    }
    const headers: Record<string, string> = {};
    request.headers.forEach((value, key) => {
      headers[key] = value;
    });
    const caller: CallRequest = {
      headers,
      query: {},
      ...(peer === undefined ? {} : { peer, ip: peer }),
    };
    let body: unknown;
    try {
      body = await request.json();
    } catch {
      return Response.json({
        jsonrpc: '2.0',
        id: null,
        error: { code: -32700, message: 'The body is no JSON' },
      });
    }
    return this._answer(body, caller, request.headers.get(A2A_VERSION_HEADER) ?? undefined);
  }

  /** Answers a JSON-RPC call: one JSON answer, or a stream of events. */
  private async _answer(body: unknown, caller: CallRequest, version?: string): Promise<Response> {
    const id = (body as { id?: unknown } | null)?.id ?? null;
    let user: User;
    try {
      const owner = await this._ownerOf(caller);
      user = owner === undefined || owner === '' ? NO_OWNER : new Owner(owner);
    } catch (e) {
      return Response.json({
        jsonrpc: '2.0',
        id,
        error: JsonRpcTransportHandler.mapToJSONRPCError(e),
      });
    }
    const context = new ServerCallContext({
      user,
      ...(version === undefined ? {} : { requestedVersion: version }),
      state: new Map<string, unknown>([
        ['headers', caller.headers],
        [CALLER_KEY, caller],
      ]),
    });
    let answer: Awaited<ReturnType<JsonRpcTransportHandler['handle']>>;
    try {
      validateVersion(context.requestedVersion, this.card, 'JSONRPC');
      answer = await this._transportOf().handle(body as Record<string, unknown>, context);
    } catch (e) {
      return Response.json({
        jsonrpc: '2.0',
        id,
        error: JsonRpcTransportHandler.mapToJSONRPCError(e),
      });
    }
    if (!(Symbol.asyncIterator in answer)) {
      return Response.json(answer);
    }
    const events = answer;
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        try {
          for await (const event of events) {
            controller.enqueue(encoder.encode(formatSSEEvent(event)));
          }
        } catch (e) {
          const error = JsonRpcTransportHandler.mapToJSONRPCError(e);
          controller.enqueue(encoder.encode(formatSSEErrorEvent({ jsonrpc: '2.0', id, error })));
        }
        controller.close();
      },
    });
    return new Response(stream, { headers: SSE_HEADERS });
  }

  /** The owner of a caller's tasks: what `ownerOf` answers, else a digest of its credential. */
  private _ownerOf(caller: CallRequest): string | undefined | Promise<string | undefined> {
    if (this._options.ownerOf !== undefined) {
      return this._options.ownerOf(caller);
    }
    const credential = caller.headers['authorization'];
    return typeof credential !== 'string' || credential === ''
      ? undefined
      : `credential:${createHash('sha256').update(credential).digest('hex')}`;
  }

  /** The JSON-RPC handler of the SDK, made once. */
  private _transportOf(): JsonRpcTransportHandler {
    if (this._transport === undefined) {
      const executor: AgentExecutor = {
        execute: (context, bus) => this._execute(context, bus),
        cancelTask: (taskId, bus) => this._cancel(taskId, bus),
      };
      const handler = new DefaultRequestHandler(
        this.card,
        new OwnedTaskStore(this._options.taskStore ?? new InMemoryTaskStore()),
        executor,
      );
      this._transport = new JsonRpcTransportHandler(handler);
    }
    return this._transport;
  }

  /** Runs the skill a message asks for, publishing the task and its end on the bus. */
  private async _execute(context: RequestContext, bus: ExecutionEventBus): Promise<void> {
    const { taskId, contextId } = context;
    const message = context.userMessage;
    const skill = this._skillOf(message);
    bus.publish(
      AgentEvent.task({
        id: taskId,
        contextId,
        status: { state: TaskState.TASK_STATE_WORKING, message: undefined, timestamp: this._now() },
        artifacts: [],
        history: [message],
        metadata: skill === undefined ? undefined : { skill },
      }),
    );
    if (skill === undefined) {
      this._end(bus, taskId, contextId, TaskState.TASK_STATE_REJECTED, [
        a2aParts.text(
          `Name the skill in metadata.skill: ${this._set.tools.map((t) => t.definition.name).join(', ')}`,
        ),
      ]);
      return;
    }
    const controller = new AbortController();
    this._running.set(taskId, { controller, contextId });
    const caller = (context.context.state.get(CALLER_KEY) as CallRequest | undefined) ?? NO_CALLER;
    try {
      const outcome = await this._set.run(
        skill,
        a2aParts.valueOf(message.parts) ?? {},
        caller,
        controller.signal,
      );
      if (controller.signal.aborted) {
        return;
      }
      if (outcome === undefined) {
        this._end(bus, taskId, contextId, TaskState.TASK_STATE_REJECTED, [
          a2aParts.text(`Unknown skill: ${skill}`),
        ]);
      } else if (!outcome.ok) {
        const state =
          outcome.status < 500 ? TaskState.TASK_STATE_REJECTED : TaskState.TASK_STATE_FAILED;
        this._end(bus, taskId, contextId, state, [
          a2aParts.data(outcome.error),
          a2aParts.text(outcome.error.message),
        ]);
      } else {
        if (outcome.value !== undefined) {
          bus.publish(
            AgentEvent.artifactUpdate({
              taskId,
              contextId,
              artifact: {
                artifactId: randomUUID(),
                name: skill,
                description: '',
                parts: [a2aParts.data(outcome.value)],
                metadata: undefined,
                extensions: [],
              },
              append: false,
              lastChunk: true,
              metadata: undefined,
            }),
          );
        }
        this._end(bus, taskId, contextId, TaskState.TASK_STATE_COMPLETED, []);
      }
    } finally {
      this._running.delete(taskId);
    }
  }

  /** Aborts a running task and ends it as canceled. */
  private _cancel(taskId: string, bus: ExecutionEventBus): Promise<void> {
    const running = this._running.get(taskId);
    if (running !== undefined) {
      running.controller.abort();
      this._end(bus, taskId, running.contextId, TaskState.TASK_STATE_CANCELED, []);
    }
    return Promise.resolve();
  }

  /** Publishes the last state of a task, with a message of the agent when there are parts. */
  private _end(
    bus: ExecutionEventBus,
    taskId: string,
    contextId: string,
    state: TaskState,
    parts: Message['parts'],
  ): void {
    const message: Message | undefined =
      parts.length === 0
        ? undefined
        : {
            messageId: randomUUID(),
            contextId,
            taskId,
            role: Role.ROLE_AGENT,
            parts,
            metadata: undefined,
            extensions: [],
            referenceTaskIds: [],
          };
    bus.publish(
      AgentEvent.statusUpdate({
        taskId,
        contextId,
        status: { state, message, timestamp: this._now() },
        metadata: undefined,
      }),
    );
  }

  /** The skill a message names; the only one when the agent has one and the message names none. */
  private _skillOf(message: Message): string | undefined {
    const named: unknown = message.metadata?.['skill'];
    if (typeof named === 'string') {
      return named;
    }
    const tools = this._set.tools;
    return tools.length === 1 ? tools[0]?.definition.name : undefined;
  }

  /** The time now, as the protocol writes it. */
  private _now(): string {
    return new Date().toISOString();
  }

  /** The agent card, built from the options and the tools. */
  private _cardOf(): AgentCard {
    const options = this._options;
    return {
      name: options.name,
      description: options.description,
      supportedInterfaces: [
        {
          url: options.url,
          protocolBinding: 'JSONRPC',
          tenant: '',
          protocolVersion: A2A_PROTOCOL_VERSION,
        },
      ],
      provider: options.provider,
      version: options.version,
      ...(options.documentationUrl === undefined
        ? {}
        : { documentationUrl: options.documentationUrl }),
      capabilities: { streaming: true, pushNotifications: false, extensions: [] },
      securitySchemes: { ...options.securitySchemes },
      securityRequirements: [...(options.securityRequirements ?? [])],
      defaultInputModes: [JSON_MEDIA_TYPE],
      defaultOutputModes: [JSON_MEDIA_TYPE],
      skills: this._set.tools.map((t) => this._skillOfTool(t)),
      signatures: [],
    };
  }

  /** The skill of a tool. */
  private _skillOfTool(tool: McpServedTool): AgentSkill {
    const { definition, options } = tool;
    return {
      id: definition.name,
      name: options.title ?? definition.name,
      description: options.description ?? '',
      tags: [...(options.tags ?? [])],
      examples: [...(options.examples ?? [])],
      inputModes: [JSON_MEDIA_TYPE],
      outputModes: [JSON_MEDIA_TYPE],
      securityRequirements: [],
    };
  }
}
