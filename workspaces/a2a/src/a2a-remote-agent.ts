import { Role, TaskState, type AgentCard, type Message, type Task } from '@a2a-js/sdk';
import {
  ClientFactory,
  ClientFactoryOptions,
  DefaultAgentCardResolver,
  JsonRpcTransportFactory,
  type Client,
} from '@a2a-js/sdk/client';
import { randomUUID } from 'node:crypto';
import { A2aCallError } from './a2a-call.error.ts';
import { A2aOriginError } from './a2a-origin.error.ts';
import { A2aTaskError } from './a2a-task.error.ts';
import { a2aParts } from './parts.ts';

/** Options of `A2aRemoteAgent.connect`. */
export interface A2aRemoteAgentOptions {
  /** The name of the agent in errors and logs; the name in its card by default. */
  readonly name?: string;
  /** The path of the card under the address; `/.well-known/agent-card.json` by default. */
  readonly cardPath?: string;
  /**
   * The origins (`https://rpc.quotes.example`) its card may send the calls to besides the origin of
   * the address; a call to any other is refused, so a card never takes the credentials elsewhere.
   */
  readonly allowedOrigins?: readonly string[];
  /** Headers sent with every request (credentials). */
  readonly headers?: Readonly<Record<string, string>>;
  /** The `fetch` to send with; the global one by default. */
  readonly fetch?: typeof fetch;
}

/** Options of a call of a skill. */
export interface A2aCallOptions {
  /** Aborts the call. */
  readonly signal?: AbortSignal;
}

/** The task states by their name in errors. */
const STATE_NAMES: Readonly<Partial<Record<TaskState, string>>> = {
  [TaskState.TASK_STATE_REJECTED]: 'rejected',
  [TaskState.TASK_STATE_FAILED]: 'failed',
  [TaskState.TASK_STATE_CANCELED]: 'canceled',
  [TaskState.TASK_STATE_INPUT_REQUIRED]: 'input-required',
  [TaskState.TASK_STATE_AUTH_REQUIRED]: 'auth-required',
};

/**
 * Another agent, called over A2A (JSON-RPC binding of `@a2a-js/sdk`): `call(skill, input)` sends
 * the input as a data part with the skill in `metadata.skill`, as `A2aAgentServer` takes it, waits
 * for the task to end and gives the value of its artifact.
 */
export class A2aRemoteAgent {
  private readonly _client: Client;
  private readonly _card: AgentCard;
  private readonly _name: string;

  private constructor(client: Client, card: AgentCard, name: string) {
    this._client = client;
    this._card = card;
    this._name = name;
  }

  /**
   * Reads the card of the agent at `url` and connects to it.
   * @throws {A2aCallError} when the card cannot be read or names no transport this client has.
   */
  static async connect(url: string, options: A2aRemoteAgentOptions = {}): Promise<A2aRemoteAgent> {
    const fetchImpl = A2aRemoteAgent._fetchOf(url, options);
    const factory = new ClientFactory(
      ClientFactoryOptions.createFrom(ClientFactoryOptions.default, {
        transports: [new JsonRpcTransportFactory({ fetchImpl })],
        cardResolver: new DefaultAgentCardResolver({ fetchImpl }),
      }),
    );
    let client: Client;
    try {
      client =
        options.cardPath === undefined
          ? await factory.createFromUrl(url)
          : await factory.createFromUrl(url, options.cardPath);
    } catch (e) {
      throw A2aCallError.from(e, { agent: options.name ?? url, op: 'card' });
    }
    const card = await client.getAgentCard();
    return new A2aRemoteAgent(client, card, options.name ?? card.name);
  }

  /** The card of the agent, as it was read. */
  get card(): AgentCard {
    return this._card;
  }

  /**
   * Calls a skill with an input and gives the value of the task's artifact (`undefined` when it
   * has none).
   * @throws {A2aCallError} when the call fails or the agent answers a protocol error.
   * @throws {A2aTaskError} when the task ends without completing; its params carry the state and
   * the error the agent sent.
   */
  async call(skill: string, input: unknown, options: A2aCallOptions = {}): Promise<unknown> {
    const message: Message = {
      messageId: randomUUID(),
      contextId: '',
      taskId: '',
      role: Role.ROLE_USER,
      parts: [a2aParts.data(input)],
      metadata: { skill },
      extensions: [],
      referenceTaskIds: [],
    };
    let result: Message | Task;
    try {
      result = await this._client.sendMessage(
        { tenant: '', message, configuration: undefined, metadata: undefined },
        options.signal === undefined ? undefined : { signal: options.signal },
      );
    } catch (e) {
      throw A2aCallError.from(e, { agent: this._name, op: skill });
    }
    if (!('status' in result)) {
      return a2aParts.valueOf(result.parts);
    }
    const state = result.status?.state;
    if (state === TaskState.TASK_STATE_COMPLETED) {
      const parts = result.artifacts.flatMap((a) => a.parts);
      return parts.length === 0 ? undefined : a2aParts.valueOf(parts);
    }
    const sent = a2aParts.valueOf(result.status?.message?.parts ?? []) as
      { readonly name?: unknown; readonly message?: unknown } | undefined;
    throw new A2aTaskError({
      agent: this._name,
      skill,
      taskId: result.id,
      state: (state === undefined ? undefined : STATE_NAMES[state]) ?? 'unknown',
      ...(typeof sent?.name === 'string' ? { remoteName: sent.name } : {}),
      ...(typeof sent?.message === 'string' ? { remoteMessage: sent.message } : {}),
    });
  }

  /**
   * The `fetch` that adds the headers of the options. It sends only to the origin of the agent's
   * address and the allowed ones, and follows no redirect: the target of a call is the card's word.
   */
  private static _fetchOf(url: string, options: A2aRemoteAgentOptions): typeof fetch {
    const base = options.fetch ?? globalThis.fetch;
    const headers = options.headers ?? {};
    const originOf = (address: string): string => URL.parse(address)?.origin ?? address;
    const own = originOf(url);
    const allowed = new Set([own, ...(options.allowedOrigins ?? []).map(originOf)]);
    return (input, init) => {
      const target = originOf(input instanceof Request ? input.url : String(input));
      if (!allowed.has(target)) {
        return Promise.reject(new A2aOriginError({ origin: own, target }));
      }
      const merged = new Headers(init?.headers);
      for (const [key, value] of Object.entries(headers)) {
        merged.set(key, value);
      }
      return base(input, { ...init, headers: merged, redirect: 'error' });
    };
  }
}
