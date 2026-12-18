import {
  CALL_REQUEST,
  type CallRequest,
  type Container,
  type HandlerContext,
  type PipelineSettings,
  type AnyClass,
} from '@leyyo/core';
import { HTTP_REQUEST, HTTP_RESPONSE } from '@leyyo/common-http';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { WebStandardStreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js';
import type { Transport } from '@modelcontextprotocol/sdk/shared/transport.js';
import {
  CallToolRequestSchema,
  ErrorCode,
  ListToolsRequestSchema,
  McpError,
  type CallToolResult,
} from '@modelcontextprotocol/sdk/types.js';
import { ToolSet, type McpServedTool } from './tool-set.ts';

/** Options of an `McpToolServer`. */
export interface McpToolServerOptions {
  /** The name of the server, sent to the client when it connects. */
  readonly name: string;
  /** The version of the server, sent to the client when it connects. */
  readonly version: string;
  /** A title of the server for people. */
  readonly title?: string;
  /** How to use the server's tools, for the model (MCP `instructions`). */
  readonly instructions?: string;
  /** The `@McpTools` classes whose `@Tool` methods it serves. */
  readonly hosts: readonly AnyClass[];
  /** Where the host instances come from; the global container by default. */
  readonly container?: Container;
  /** The application-wide middleware; the global `pipeline` of `@leyyo/core` by default. */
  readonly pipeline?: PipelineSettings;
}

/** The caller of a transport that tells nothing about it (stdio). */
const NO_CALLER: CallRequest = { headers: {}, query: {} };

/**
 * Serves `@Tool` methods as the tools of an MCP server (Model Context Protocol). `tools/list`
 * gives each tool with the JSON Schema of its input (and of its output when it is an object),
 * read from its DTO by `@leyyo/doc`; `tools/call` runs the handler's whole pipeline, as a route
 * runs: the enrichers, the request checks (security, reading the headers of the call from
 * `CALL_REQUEST`), the input pipeline, the input checks, the interceptors and the output
 * pipeline. A failing call answers a tool result with `isError` and the error answer of the core
 * (its name and message), so the model can read it.
 *
 * Transports: `handle` answers a Web `Request` (Streamable HTTP, stateless, JSON answers), `answer`
 * does the same inside a route of `@leyyo/server`, and `connect` serves any transport of the SDK
 * (`StdioServerTransport`).
 * @see MCP 2025-11-25
 */
export class McpToolServer {
  private readonly _options: McpToolServerOptions;
  private readonly _set: ToolSet;

  constructor(options: McpToolServerOptions) {
    this._options = options;
    this._set = new ToolSet(options);
  }

  /**
   * The tools, compiled at the first use (so a container started later is found).
   * @throws {DeveloperError} `leyyo.llm.mcp.not-a-tool-host` for a class without `@McpTools`,
   * `leyyo.llm.mcp.duplicate-tool` for two tools of one name, `leyyo.llm.mcp.input-not-object` for
   * an input that is not an object, and the errors of `compileHandler`.
   */
  get tools(): readonly McpServedTool[] {
    return this._set.tools;
  }

  /**
   * Answers a request of the Streamable HTTP transport, statelessly: every `POST` gets its JSON
   * answer, no session and no event stream; `GET` and `DELETE` answer 405. The headers of the
   * request are the headers of each tool call (`CALL_REQUEST`); `peer` is the address of the
   * connection, which the request itself does not carry.
   */
  async handle(request: Request, peer?: string): Promise<Response> {
    const headers: Record<string, string> = {};
    request.headers.forEach((value, key) => {
      headers[key] = value;
    });
    return this._respond(request, {
      headers,
      query: {},
      ...(peer === undefined ? {} : { peer, ip: peer }),
    });
  }

  /**
   * Answers the MCP request of a route of `@leyyo/server`: a `@Post` route with `@RawInput()` and
   * `@RawOutput()` returns `mcp.answer(ctx)`. The route's own middleware (`@Authenticate`, the
   * rate limits) runs first; the tool calls take the caller of the route (`CALL_REQUEST`: its
   * headers, address and TLS) and run their own pipeline.
   */
  async answer(ctx: HandlerContext): Promise<unknown> {
    const request = ctx.get(HTTP_REQUEST);
    const control = ctx.get(HTTP_RESPONSE);
    // The server sets the caller of every call; the tools take it as it is.
    const caller = ctx.get(CALL_REQUEST);
    const response = await this._respond(
      new Request(`http://localhost${request.path}`, {
        method: request.method,
        headers: request.headers,
      }),
      caller,
      request.body,
    );
    control.setStatus(response.status);
    const text = await response.text();
    return text === '' ? undefined : (JSON.parse(text) as unknown);
  }

  /**
   * Serves the tools over a transport of the SDK, e.g. `new StdioServerTransport()`; closing the
   * returned server ends it. `caller` stands for the headers of the calls when the transport has
   * none (stdio); a transport that has them (`requestInfo`) gives its own.
   */
  async connect(transport: Transport, caller: CallRequest = NO_CALLER): Promise<McpServer> {
    const server = this._server(caller);
    await server.connect(transport);
    return server;
  }

  /** Answers one request with a server and a transport of its own. */
  private async _respond(
    request: Request,
    caller: CallRequest,
    parsedBody?: unknown,
  ): Promise<Response> {
    if (request.method !== 'POST') {
      return new Response(null, { status: 405, headers: { allow: 'POST' } });
    }
    const server = this._server(caller);
    // Without a session id generator the transport is stateless.
    const transport = new WebStandardStreamableHTTPServerTransport({ enableJsonResponse: true });
    await server.connect(transport);
    try {
      return await transport.handleRequest(
        request,
        parsedBody === undefined ? undefined : { parsedBody },
      );
    } finally {
      await server.close();
    }
  }

  /** An SDK server whose tool calls run as `caller`. */
  private _server(caller: CallRequest): McpServer {
    const { name, version, title, instructions } = this._options;
    // The tools have JSON Schemas of their own, so the handlers go to the protocol server itself,
    // not through `registerTool`, which wants zod schemas.
    const server = new McpServer(
      { name, version, ...(title === undefined ? {} : { title }) },
      {
        capabilities: { tools: { listChanged: false } },
        ...(instructions === undefined ? {} : { instructions }),
      },
    );
    server.server.setRequestHandler(ListToolsRequestSchema, () => ({
      tools: this._set.tools.map((t) => t.definition),
    }));
    server.server.setRequestHandler(CallToolRequestSchema, (request, extra) => {
      const headers = extra.requestInfo?.headers;
      const own = headers === undefined || caller !== NO_CALLER ? caller : this._callerOf(headers);
      return this._call(request.params.name, request.params.arguments, own, extra.signal);
    });
    return server;
  }

  /** The caller of a transport that gives the headers of the request. */
  private _callerOf(headers: Readonly<Record<string, string | string[] | undefined>>): CallRequest {
    const flat: Record<string, string> = {};
    for (const [key, value] of Object.entries(headers)) {
      if (value !== undefined) {
        flat[key.toLowerCase()] = Array.isArray(value) ? value.join(', ') : value;
      }
    }
    return { headers: flat, query: {} };
  }

  /** Runs a tool through its pipeline and answers its result for MCP. */
  private async _call(
    name: string,
    args: Readonly<Record<string, unknown>> | undefined,
    caller: CallRequest,
    signal: AbortSignal,
  ): Promise<CallToolResult> {
    const outcome = await this._set.run(name, args, caller, signal);
    if (outcome === undefined) {
      throw new McpError(ErrorCode.InvalidParams, `Unknown tool: ${name}`);
    }
    if (!outcome.ok) {
      return { isError: true, content: [{ type: 'text', text: JSON.stringify(outcome.error) }] };
    }
    const body = outcome.value;
    if (body === undefined) {
      return { content: [] };
    }
    const text = typeof body === 'string' ? body : JSON.stringify(body);
    const isObject = typeof body === 'object' && body !== null && !Array.isArray(body);
    return {
      content: [{ type: 'text', text }],
      ...(this._set.find(name)?.definition.outputSchema !== undefined && isObject
        ? { structuredContent: body as Record<string, unknown> }
        : {}),
    };
  }
}
