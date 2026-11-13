import type { LlmImagePart, LlmToolCall, LlmToolResultPart } from '@leyyo/llm';
import type {
  OpenaiComputer,
  OpenaiComputerCall,
  OpenaiComputerOutput,
  OpenaiSafetyCheck,
} from './types.ts';

class OpenaiComputerImpl implements OpenaiComputer {
  readonly toolName: string = 'computer';

  callOf(call: LlmToolCall): OpenaiComputerCall | undefined {
    const { actions, safetyChecks, itemId } = call.input;
    if (
      call.name !== this.toolName ||
      !Array.isArray(actions) ||
      !Array.isArray(safetyChecks) ||
      typeof itemId !== 'string'
    ) {
      return undefined;
    }
    return call.input as unknown as OpenaiComputerCall;
  }

  resultOf(
    call: LlmToolCall,
    screenshot: LlmImagePart,
    acknowledged: readonly OpenaiSafetyCheck[] = [],
  ): LlmToolResultPart {
    const output: OpenaiComputerOutput = {
      screenshot: screenshot.url ?? `data:${screenshot.mediaType};base64,${screenshot.data}`,
      ...(acknowledged.length === 0 ? {} : { acknowledgedSafetyChecks: acknowledged }),
    };
    return {
      type: 'tool-result',
      id: call.id,
      name: this.toolName,
      output: JSON.stringify(output),
    };
  }
}

/** The computer use of `@leyyo/llm-openai`: reads computer calls and makes their results. */
export const openaiComputer: OpenaiComputer = new OpenaiComputerImpl();
