<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██
░██░██
░██░██░█████████████        ░█████████████  ░███████ ░████████
░██░██░██   ░██   ░██░██████░██   ░██   ░██░██    ░██░██    ░██
░██░██░██   ░██   ░██       ░██   ░██   ░██░██       ░██    ░██
░██░██░██   ░██   ░██       ░██   ░██   ░██░██    ░██░███   ░██
░██░██░██   ░██   ░██       ░██   ░██   ░██ ░███████ ░██░█████
                                                     ░██
                                                     ░██
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 mcp
🟩 model-context-protocol
🟩 experimental

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: experimental, no stability promise yet.

# @leyyo/llm-mcp

The handlers of a Leyyo service as the tools of an MCP server (Model Context Protocol), on the
official SDK `@modelcontextprotocol/sdk` (a peer dependency). A method marked `@Tool` is a tool;
the JSON Schema of its input comes from its DTO (`@leyyo/doc`), and a call runs the whole pipeline
of the handler, as a route runs: the enrichers, the request checks (security), the input pipeline,
the input checks, the interceptors and the output pipeline.

```ts
import { Field, inject, Input, Output } from '@leyyo/core';
import { McpTools, McpToolServer, Tool } from '@leyyo/llm-mcp';
import { OrderService } from './order.service.ts';

class OrderQueryDto {
  @Field('leyyo.core.Integer')
  orderId!: number;
}

class OrderDto {
  @Field('leyyo.core.Integer')
  orderId!: number;
  @Field('leyyo.core.PlainText')
  status!: string;
}

@McpTools()
class OrderTools {
  private readonly orders = inject(OrderService);

  @Tool({ name: 'orders.find', description: 'The order of an id', hints: { readOnly: true } })
  @Input(OrderQueryDto)
  @Output(OrderDto)
  find(input: OrderQueryDto): Promise<OrderDto> {
    return this.orders.get(input.orderId);
  }
}

const mcp = new McpToolServer({ name: 'orders', version: '1.0.0', hosts: [OrderTools] });
```

## Tools

- `@McpTools()` marks the class; like a controller it is injectable without `@Injectable`. Its
  handlers run in the context `mcp`, so the middleware they carry names that context
  (`contexts: ['mcp']`).
- `@Tool(options)` marks a method: `name` (the method's name by default; 1 to 128 letters,
  digits, `_`, `-`, `.`), `title`, `description` (what the model reads to choose the tool) and
  `hints` (`readOnly`, `destructive`, `idempotent`, `openWorld`, MCP's tool annotations).
- `tools/list` gives each tool with `inputSchema`, the JSON Schema of its `@Input` (or of the
  input `leyyo extract` recorded): the class at the root in place, the classes it uses under
  `$defs`. A tool with `@NoInput()` takes `{ type: 'object' }`. An input that is no object is
  refused (`leyyo.llm.mcp.input-not-object`), since MCP sends the arguments as one object.
- When the output is an object, `outputSchema` is its schema and the answer carries it as
  `structuredContent` too; every answer has the value as JSON text in `content`. A handler that
  returns an async iterable answers its items as one array.
- A call that fails (a refused input, a failed check, an error of the handler) answers a tool
  result with `isError: true` and the error answer of the core as its text (`name`, `message`,
  `params`), so the model can read it and try again. An unknown tool is a protocol error
  (`InvalidParams`).
- The server refuses at its first use a class without `@McpTools`
  (`leyyo.llm.mcp.not-a-tool-host`) and two tools of one name (`leyyo.llm.mcp.duplicate-tool`);
  `@Tool` refuses a name MCP does not allow (`leyyo.llm.mcp.invalid-tool-name`).

## Security

The headers of the MCP request are the headers of every tool call (`CALL_REQUEST` of
`@leyyo/core`), so the security of `@leyyo/security` (2.0.47 or later, which counts the context
`mcp`) runs on a tool as on a route: `@Authenticate()`, `@HasPermission(...)`, the policies, on
the class or the method.

```ts
@McpTools()
@Authenticate()
class OrderTools {
  @Tool({ description: 'Refunds an order' })
  @HasPermission('orders:refund')
  @Input(RefundDto)
  @Output(RefundDto)
  refund(input: RefundDto): Promise<RefundDto> { ... }
}
```

A failed check answers a tool error (`leyyo.core.UnauthorizedError`, `leyyo.core.ForbiddenError`)
the model can read. In `@leyyo/server`, `@Authenticate` on the route in front of `answer(ctx)`
guards the whole endpoint as well.

## Transports

- **Streamable HTTP, on its own**: `mcp.handle(request, peer?)` answers a Web `Request` with a
  `Response`, stateless (no session, JSON answers instead of an event stream); `GET` and `DELETE`
  answer 405. It fits every server that speaks `Request` / `Response` (Hono, Bun, Deno, a
  function platform).
- **Streamable HTTP, in `@leyyo/server`**: a route returns `mcp.answer(ctx)`. The route's own
  middleware runs first (`@Authenticate`, rate limits, CORS), and the tools take the route's
  caller: its headers, its address and its TLS.

  ```ts
  @Controller({ path: '/mcp' })
  class McpController {
    @Post()
    @RawInput()
    @RawOutput()
    handle(_body: unknown, ctx: HandlerContext): Promise<unknown> {
      return mcp.answer(ctx);
    }
  }
  ```

- **Any transport of the SDK**: `mcp.connect(transport, caller?)` serves stdio
  (`new StdioServerTransport()`), a transport of sessions
  (`WebStandardStreamableHTTPServerTransport` with a `sessionIdGenerator`) or one in memory. A
  transport that tells the headers of each request gives them to the calls; for one that does
  not (stdio), `caller` stands for them.

## Options of `McpToolServer`

| Option         | What it is                                                         |
| -------------- | ------------------------------------------------------------------ |
| `name`         | the server's name, sent to the client                              |
| `version`      | the server's version, sent to the client                           |
| `title`        | a title for people                                                 |
| `instructions` | how to use the tools, for the model                                |
| `hosts`        | the `@McpTools` classes                                            |
| `container`    | where the host instances come from; the global container otherwise |
| `pipeline`     | the application-wide middleware; the global `pipeline` otherwise   |

`mcp.tools` lists the served tools (their definitions, options, classes and methods).

## The tool set

`ToolSet({ hosts, container?, pipeline? })` is what the protocols share: `tools` (compiled at the
first use), `find(name)`, and `run(name, args, caller, signal?)`, which runs a tool through its
pipeline as `caller` and gives `{ ok: true, value }` or `{ ok: false, status, error }` (the error
answer of the core); `undefined` for an unknown tool. `@leyyo/llm-a2a` serves the same tools as
the skills of an A2A agent; `tags` and `examples` of `@Tool` are for its agent card.
