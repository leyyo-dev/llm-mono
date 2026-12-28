import {
  builtin,
  defineEndpoint,
  defineHost,
  registry,
  setupError,
  type AnyClass,
} from '@leyyo/core';
import { FQN } from './leyyo/namespace.ts';

/** The context the tools run in: their middleware names it (`contexts: ['mcp']`). */
export const MCP_CONTEXT = 'mcp';

// The registry is global and tests load this module again; the context is defined once.
if (!registry.isContext(MCP_CONTEXT)) {
  registry.defineContext(MCP_CONTEXT);
}

/**
 * Hints about a tool for the client (MCP `ToolAnnotations`); a client never trusts them for its
 * security decisions.
 * @see MCP 2025-06-18 Tools
 */
export interface ToolHints {
  /** The tool changes nothing. */
  readonly readOnly?: boolean;
  /** The tool may delete or overwrite (only when it is not read-only). */
  readonly destructive?: boolean;
  /** A second call with the same arguments changes nothing more. */
  readonly idempotent?: boolean;
  /** The tool reaches a world outside the service (the web, another system). */
  readonly openWorld?: boolean;
}

/** Options of `@Tool`. */
export interface ToolOptions {
  /**
   * The name the client calls the tool by: 1 to 128 letters, digits, `_`, `-` and `.`; the name
   * of the method by default.
   */
  readonly name?: string;
  /** A title for people. */
  readonly title?: string;
  /** What the tool does and when to call it, for the model. */
  readonly description?: string;
  /** Hints about its effects. */
  readonly hints?: ToolHints;
  /** Words that group the tool, for the skills of an A2A agent card (`@leyyo/llm-a2a`). */
  readonly tags?: readonly string[];
  /** Sample requests in words, for the skills of an A2A agent card. */
  readonly examples?: readonly string[];
}

/**
 * A tool name of the MCP specification: 1 to 128 characters of `A-Z`, `a-z`, `0-9`, `_`, `-`, `.`.
 * @see MCP 2025-11-25 Tools
 */
const TOOL_NAME = /^[A-Za-z0-9_.-]{1,128}$/;

const hostDef = builtin(FQN.of('McpTools'), () =>
  defineHost({ fqn: FQN.of('McpTools'), context: MCP_CONTEXT }),
);

const toolDef = builtin(FQN.of('Tool'), () =>
  defineEndpoint<ToolOptions>({
    fqn: FQN.of('Tool'),
    context: MCP_CONTEXT,
    validate: (options) => {
      const name = options.name;
      if (name !== undefined && !TOOL_NAME.test(name)) {
        throw setupError(
          'leyyo.llm.mcp.invalid-tool-name',
          `@Tool takes a name of 1 to 128 letters, digits, '_', '-' and '.': '${name}'`,
          {
            name,
            hint: 'MCP clients and the models refuse other characters in the name of a tool.',
            fix: "Write the name without spaces or other signs, e.g. @Tool({ name: 'orders.find' }), or leave it out to use the method's name.",
          },
        );
      }
    },
  }),
);

/**
 * Marks a class whose `@Tool` methods an MCP server serves. Like a controller it is injectable
 * without `@Injectable`; its middleware names the context `mcp`.
 */
export const McpTools = hostDef.factory(() => hostDef.decorate());

/**
 * Marks a method as a tool of the MCP server: its input type (`@Input`, or the record of
 * `leyyo extract`) is the input schema the client sees, and a call runs the whole pipeline of the
 * handler: the request checks (security), the input pipeline, the input checks, the interceptors,
 * the output pipeline.
 * @throws {DeveloperError} `leyyo.llm.mcp.invalid-tool-name` for a name MCP does not allow.
 */
export const Tool = toolDef.factory((options: ToolOptions = {}) => toolDef.decorate(options));

/** A `@Tool` method of a class and its options. */
export interface ToolEntry {
  readonly member: string;
  readonly options: ToolOptions;
}

/** Reads the tool classes. */
export interface ToolReader {
  /** Whether the class has `@McpTools`. */
  isHost(cls: AnyClass): boolean;
  /** The `@Tool` methods of a class, in the order of the class. */
  entriesOf(cls: AnyClass): readonly ToolEntry[];
}

class ToolReaderImpl implements ToolReader {
  isHost(cls: AnyClass): boolean {
    return registry.has(cls, hostDef);
  }

  entriesOf(cls: AnyClass): readonly ToolEntry[] {
    return registry
      .decoratorsOf(cls, { def: toolDef })
      .filter((e) => e.member !== undefined)
      .map((e) => ({ member: String(e.member), options: e.options as ToolOptions }));
  }
}

/** Reads `@McpTools` and `@Tool`. */
export const toolReader: ToolReader = new ToolReaderImpl();
