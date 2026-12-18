import {
  CALL_REQUEST,
  compileHandler,
  setupError,
  type AnyClass,
  type CallRequest,
  type Container,
  type ErrorResponse,
  type HandlerPlan,
  type PipelineSettings,
  type TypeNode,
} from '@leyyo/core';
import { SchemaBuilder, type JsonSchema } from '@leyyo/doc';
import type { Tool as McpToolDefinition } from '@modelcontextprotocol/sdk/types.js';
import { toolReader, type ToolOptions } from './tool.ts';

/** Options of a `ToolSet`. */
export interface ToolSetOptions {
  /** The `@McpTools` classes whose `@Tool` methods it holds. */
  readonly hosts: readonly AnyClass[];
  /** Where the host instances come from; the global container by default. */
  readonly container?: Container;
  /** The application-wide middleware; the global `pipeline` of `@leyyo/core` by default. */
  readonly pipeline?: PipelineSettings;
}

/** A tool as a set holds it: its definition for a client and the method that runs it. */
export interface McpServedTool {
  /** The definition `tools/list` sends: name, description, input and output schema. */
  readonly definition: McpToolDefinition;
  /** The options of its `@Tool`. */
  readonly options: ToolOptions;
  /** The class and the method that run it. */
  readonly host: AnyClass;
  readonly member: string;
}

/**
 * What a run of a tool gave: its value (the items of a stream as one array; `undefined` when it
 * returned none), or the error answer of the core with its status.
 */
export type ToolOutcome =
  | { readonly ok: true; readonly value: unknown }
  | { readonly ok: false; readonly status: number; readonly error: ErrorResponse };

/** A served tool with its plan. */
interface CompiledTool extends McpServedTool {
  readonly plan: HandlerPlan;
}

/** The prefix of the references `SchemaBuilder` writes by default. */
const DEFS = '#/$defs/';

/**
 * The `@Tool` methods of some `@McpTools` classes, compiled with `compileHandler` of
 * `@leyyo/core` at the first use, with their JSON Schemas read from their DTOs by `@leyyo/doc`.
 * The protocols (MCP, A2A) serve a set; `run` calls a tool through its whole pipeline.
 */
export class ToolSet {
  private readonly _options: ToolSetOptions;
  private _tools: ReadonlyMap<string, CompiledTool> | undefined;

  constructor(options: ToolSetOptions) {
    this._options = options;
  }

  /**
   * The tools, compiled at the first use (so a container started later is found).
   * @throws {DeveloperError} `leyyo.llm.mcp.not-a-tool-host` for a class without `@McpTools`,
   * `leyyo.llm.mcp.duplicate-tool` for two tools of one name, `leyyo.llm.mcp.input-not-object` for
   * an input that is not an object, and the errors of `compileHandler`.
   */
  get tools(): readonly McpServedTool[] {
    return [...this._compiled().values()].map(({ definition, options, host, member }) => ({
      definition,
      options,
      host,
      member,
    }));
  }

  /** The tool of a name; `undefined` when there is none. */
  find(name: string): McpServedTool | undefined {
    return this._compiled().get(name);
  }

  /**
   * Runs a tool through its pipeline as `caller` (`CALL_REQUEST`): the enrichers, the request
   * checks, the input pipeline, the input checks, the interceptors and the output pipeline.
   * `signal` aborts the call. `undefined` for an unknown tool.
   */
  async run(
    name: string,
    args: unknown,
    caller: CallRequest,
    signal?: AbortSignal,
  ): Promise<ToolOutcome | undefined> {
    const tool = this._compiled().get(name);
    if (tool === undefined) {
      return undefined;
    }
    const result = await tool.plan.invoke(args ?? {}, (ctx) => {
      ctx.setLocal(CALL_REQUEST, caller);
      if (signal !== undefined) {
        ctx.$leyyo.follow(signal);
      }
    });
    if (!result.ok) {
      return { ok: false, status: result.status, error: result.body };
    }
    return {
      ok: true,
      value: result.stream === undefined ? result.body : await this._collect(result.stream),
    };
  }

  /** The items of a handler that returned an async iterable, as one array. */
  private async _collect(stream: AsyncIterable<unknown>): Promise<unknown[]> {
    const items: unknown[] = [];
    for await (const item of stream) {
      items.push(item);
    }
    return items;
  }

  /** The compiled tools by name, built once. */
  private _compiled(): ReadonlyMap<string, CompiledTool> {
    if (this._tools !== undefined) {
      return this._tools;
    }
    const { container, pipeline } = this._options;
    const tools = new Map<string, CompiledTool>();
    for (const host of this._options.hosts) {
      if (!toolReader.isHost(host)) {
        throw setupError(
          'leyyo.llm.mcp.not-a-tool-host',
          `${host.name} has no @McpTools; an MCP server serves only the @Tool methods of such classes`,
          {
            target: host.name,
            hint: '@McpTools marks the class whose methods run as tools, in the context mcp.',
            fix: `Put @McpTools() on ${host.name}, or leave it out of the hosts of the server.`,
          },
        );
      }
      for (const entry of toolReader.entriesOf(host)) {
        const name = entry.options.name ?? entry.member;
        const other = tools.get(name);
        if (other !== undefined) {
          throw setupError(
            'leyyo.llm.mcp.duplicate-tool',
            `Two tools are named ${name}: ${other.host.name}.${other.member} and ${host.name}.${entry.member}`,
            {
              name,
              hint: 'The client calls a tool by its name; two tools of one name leave it open which one runs.',
              fix: `Give one of them another name: @Tool({ name: '...' }) on ${host.name}.${entry.member}.`,
            },
          );
        }
        const plan = compileHandler(host, entry.member, {
          ...(container === undefined ? {} : { container }),
          ...(pipeline === undefined ? {} : { pipeline }),
        });
        tools.set(name, {
          definition: this._definitionOf(name, entry.options, plan, `${host.name}.${entry.member}`),
          options: entry.options,
          host,
          member: entry.member,
          plan,
        });
      }
    }
    this._tools = tools;
    return tools;
  }

  /** The definition of a tool for `tools/list`. */
  private _definitionOf(
    name: string,
    options: ToolOptions,
    plan: HandlerPlan,
    where: string,
  ): McpToolDefinition {
    const input =
      plan.input === undefined ? { type: 'object' } : this._objectSchemaOf(plan.input, 'input');
    if (input === undefined) {
      throw setupError(
        'leyyo.llm.mcp.input-not-object',
        `The input of the tool ${where} is not an object; MCP passes the arguments of a tool as one`,
        {
          target: where,
          hint: 'A client sends the arguments of a tool as a JSON object, described by the input schema.',
          fix: `Give ${where} a DTO class as its input (@Input(SomeDto)), with the value as one of its fields.`,
        },
      );
    }
    const output =
      plan.output === undefined ? undefined : this._objectSchemaOf(plan.output, 'output');
    const hints = options.hints;
    return {
      name,
      ...(options.title === undefined ? {} : { title: options.title }),
      ...(options.description === undefined ? {} : { description: options.description }),
      inputSchema: input as McpToolDefinition['inputSchema'],
      ...(output === undefined
        ? {}
        : { outputSchema: output as NonNullable<McpToolDefinition['outputSchema']> }),
      ...(hints === undefined
        ? {}
        : {
            annotations: {
              ...(options.title === undefined ? {} : { title: options.title }),
              ...(hints.readOnly === undefined ? {} : { readOnlyHint: hints.readOnly }),
              ...(hints.destructive === undefined ? {} : { destructiveHint: hints.destructive }),
              ...(hints.idempotent === undefined ? {} : { idempotentHint: hints.idempotent }),
              ...(hints.openWorld === undefined ? {} : { openWorldHint: hints.openWorld }),
            },
          }),
    };
  }

  /**
   * The JSON Schema of a type when it is an object, with the definitions of the classes it uses:
   * a class at the root is written in place (MCP wants `type: 'object'` there) and kept in
   * `$defs` for the references to it. `undefined` for any other type.
   */
  private _objectSchemaOf(node: TypeNode, direction: 'input' | 'output'): JsonSchema | undefined {
    const builder = new SchemaBuilder({ direction });
    const root = builder.of(node);
    const defs = builder.defs;
    const ref = root['$ref'];
    const schema =
      typeof ref === 'string' && ref.startsWith(DEFS)
        ? (defs[ref.slice(DEFS.length)] ?? root)
        : root;
    if (schema['type'] !== 'object') {
      return undefined;
    }
    return Object.keys(defs).length === 0 ? { ...schema } : { ...schema, $defs: { ...defs } };
  }
}
