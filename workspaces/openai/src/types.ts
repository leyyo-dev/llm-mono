import type { LlmImagePart, LlmToolCall, LlmToolResultPart } from '@leyyo/llm';
import type { OpenaiComputerEnvironment } from './openai-computer-environment.ts';

/**
 * OpenAI's computer use tool (`computer_use_preview` of the Responses API): the display the model
 * sees and the kind of computer. The application drives the computer itself.
 */
export interface OpenaiComputerUse {
  /** The width of the display, in pixels. */
  readonly displayWidth: number;
  /** The height of the display, in pixels. */
  readonly displayHeight: number;
  /** The kind of computer. */
  readonly environment: OpenaiComputerEnvironment;
}

/** A point of the display, in pixels from its top left corner. */
export interface OpenaiComputerPoint {
  /** From the left. */
  readonly x: number;
  /** From the top. */
  readonly y: number;
}

/** What the model asks the computer to do; the keys held are given by their names (`CTRL`). */
export type OpenaiComputerAction =
  | {
      readonly type: 'click';
      readonly x: number;
      readonly y: number;
      readonly button: 'left' | 'right' | 'wheel' | 'back' | 'forward';
      readonly keys?: readonly string[];
    }
  | {
      readonly type: 'double-click';
      readonly x: number;
      readonly y: number;
      readonly keys?: readonly string[];
    }
  | {
      readonly type: 'drag';
      readonly path: readonly OpenaiComputerPoint[];
      readonly keys?: readonly string[];
    }
  | { readonly type: 'keypress'; readonly keys: readonly string[] }
  | {
      readonly type: 'move';
      readonly x: number;
      readonly y: number;
      readonly keys?: readonly string[];
    }
  | { readonly type: 'screenshot' }
  | {
      readonly type: 'scroll';
      readonly x: number;
      readonly y: number;
      readonly scrollX: number;
      readonly scrollY: number;
      readonly keys?: readonly string[];
    }
  | { readonly type: 'type'; readonly text: string }
  | { readonly type: 'wait' };

/** A safety check OpenAI asks the application to acknowledge before it runs a computer call. */
export interface OpenaiSafetyCheck {
  /** The id of the check. */
  readonly id: string;
  /** The kind of the check, e.g. `malicious_instructions`. */
  readonly code?: string;
  /** What the check found. */
  readonly message?: string;
}

/**
 * A call of the computer in an answer: the `input` of its tool call, named
 * `openaiComputer.toolName`.
 */
export interface OpenaiComputerCall {
  /** What to do, in order. */
  readonly actions: readonly OpenaiComputerAction[];
  /** The safety checks waiting; acknowledge them in the result, or stop. */
  readonly safetyChecks: readonly OpenaiSafetyCheck[];
  /** The id of the call's item in the Responses API, sent back with the call. */
  readonly itemId: string;
}

/** The output of a computer call's result, as JSON in its `output`. */
export interface OpenaiComputerOutput {
  /** The screenshot after the actions: its `https:` address or a `data:` URL. */
  readonly screenshot: string;
  /** The safety checks of the call the application acknowledges. */
  readonly acknowledgedSafetyChecks?: readonly OpenaiSafetyCheck[];
}

/**
 * The computer use of `@leyyo/llm-openai`: reads the computer calls of an answer and makes their
 * results. A computer call is a tool call named `toolName`; `run` ends its loop at one (no
 * handler has that name), so the application performs the actions, takes a screenshot and sends
 * `resultOf(...)` in a tool message of the next chat.
 */
export interface OpenaiComputer {
  /** The name of the computer's tool calls and of their results: `computer`. */
  readonly toolName: string;

  /** The computer call of a tool call; `undefined` for a call of another tool. */
  callOf(call: LlmToolCall): OpenaiComputerCall | undefined;

  /**
   * The result of a computer call: the screenshot after its actions (inline or by URL), with the
   * safety checks of the call that the application acknowledges.
   */
  resultOf(
    call: LlmToolCall,
    screenshot: LlmImagePart,
    acknowledged?: readonly OpenaiSafetyCheck[],
  ): LlmToolResultPart;
}
