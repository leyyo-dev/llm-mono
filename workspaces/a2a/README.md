<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██                           ░██████
░██░██                          ░██   ░██
░██░██░█████████████   ░██████        ░██░██████
░██░██░██   ░██   ░██░██████░██   ░█████      ░██
░██░██░██   ░██   ░██  ░███████  ░██     ░███████
░██░██░██   ░██   ░██ ░██   ░██ ░██     ░██   ░██
░██░██░██   ░██   ░██  ░█████░██░████████░█████░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 a2a
🟩 agent2agent
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-a2a

The `@Tool` methods of a Leyyo service (`@leyyo/llm-mcp`) as the skills of an A2A agent
(Agent2Agent protocol 1.0, JSON-RPC binding), and a client to call other agents; both on the
official SDK `@a2a-js/sdk` (a peer dependency). A task runs the handler's whole pipeline, as a
route and an MCP tool call do: the request checks (security), the input pipeline, the input
checks, the interceptors and the output pipeline.

```ts
import { A2aAgentServer } from '@leyyo/llm-a2a';

const agent = new A2aAgentServer({
  name: 'quotes',
  description: 'Quotes of orders',
  version: '1.0.0',
  url: 'https://quotes.velo.example/a2a',
  hosts: [QuoteTools], // @McpTools classes of @leyyo/llm-mcp
});

// Any server of Web Request / Response (Hono, Bun, Deno, a function platform):
const response = await agent.handle(request, peerAddress);
```

## The agent

- `GET` of a path ending in `/.well-known/agent-card.json` answers the agent card: the options
  (`name`, `description`, `version`, `url`, `provider`, `documentationUrl`, `securitySchemes`,
  `securityRequirements`) and one skill per tool. A skill's id is the tool's name; its name, its
  description, its `tags` and its `examples` come from `@Tool`. Streaming is on, push
  notifications are off.
- `POST` takes the JSON-RPC calls of the SDK: `SendMessage`, `SendStreamingMessage` (server-sent
  events), `GetTask`, `ListTasks`, `CancelTask`, `SubscribeToTask`. A call whose `A2A-Version`
  the card does not list is refused. Other methods answer 405.
- A message names its skill in `metadata.skill` (an agent of one skill needs none) and carries
  the input as a data part, or as a JSON object in a text part.
- The task starts `working` and ends:

  | End         | When                                                                                         |
  | ----------- | -------------------------------------------------------------------------------------------- |
  | `completed` | the handler answered; its value is a data artifact named after the skill (none for no value) |
  | `rejected`  | no skill, an unknown skill, or an error of status 4xx (a refused input, a failed check)      |
  | `failed`    | any other error                                                                              |
  | `canceled`  | `CancelTask` came; the handler's signal is aborted                                           |

  A rejected or failed task's status message carries the error answer of the core as a data part
  (`name`, `message`, `params`) and its message as a text part.

- The headers of the HTTP request are the headers of the tool call (`CALL_REQUEST` of
  `@leyyo/core`); `peer`, the second argument of `handle`, is the address of the connection.
- Tasks are kept by the SDK's `TaskStore`: in memory by default (one process), `taskStore` for
  another, which must keep the tasks of each `context.user.userName` apart.
- A task belongs to its sender (llm-t380): another caller gets `Task not found` from `GetTask`,
  `CancelTask` and `SubscribeToTask`, and `ListTasks` answers a caller's own tasks only. The owner
  is the credential, a digest of the `Authorization` header, so a renewed token no longer reaches
  the tasks of the old one. `ownerOf` answers another, e.g. the subject of the token, and must
  verify it itself (llm-t382):

  ```ts
  new A2aAgentServer({ ..., ownerOf: async (caller) => (await verify(caller.headers)).sub });
  ```

- A caller without an owner (no `Authorization`, `undefined` of `ownerOf`) reaches its task by its
  random id only: `ListTasks` answers it an empty list (llm-t381).

## Calling another agent

```ts
import { A2aRemoteAgent, A2aTaskError } from '@leyyo/llm-a2a';

const quotes = await A2aRemoteAgent.connect('https://quotes.velo.example', {
  headers: { authorization: `Bearer ${token}` },
});
const quote = await quotes.call('quotes.get', { orderId: 7 });
```

- `connect(url, options)` reads the card (`cardPath`, `/.well-known/agent-card.json` by default);
  `headers` go with every request and `fetch` replaces the global one.
- `call(skill, input, { signal })` sends the input as a data part with the skill in
  `metadata.skill`, waits for the task to end and gives the value of its artifact.
- **Behaviour change (2026-12-24):** the calls go only to the origin of the address (scheme, host and
  port) and to the `allowedOrigins`; the card is the agent's own word, so it cannot send the headers
  and the input to another server (llm-t390). A call refused for it is an `A2aCallError` whose cause (`$causes`) is
  `A2aOriginError` (`origin`, `target`). Redirects are not followed, for the card either: give the
  final address. An agent whose card names another host needs
  `allowedOrigins: ['https://rpc.quotes.velo.example']`.
- `A2aCallError` (params `agent`, `op`): the card could not be read, the connection failed or the
  agent answered a protocol error; the original is its cause.
- `A2aTaskError` (params `agent`, `skill`, `taskId`, `state`, and `remoteName`, `remoteMessage`
  when the agent sent its error): the task was rejected, failed or canceled, or waits for input or
  credentials.

## Not yet

- An agent that talks in words: a text message read by a model (`@leyyo/llm`) that picks the
  skills itself.
- Push notifications, the REST and gRPC bindings, and a route of `@leyyo/server` (server-sent
  events through the route).
