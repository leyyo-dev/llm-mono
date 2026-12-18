import type { Part } from '@a2a-js/sdk';

/** The media type of the data parts this package writes and reads. */
export const JSON_MEDIA_TYPE = 'application/json';

/** The parts of A2A messages and artifacts as this package uses them. */
export interface A2aParts {
  /** A data part of a JSON value. */
  data(value: unknown): Part;
  /** A text part. */
  text(value: string): Part;
  /**
   * The value of the first data part; else the first text part read as JSON when it is an
   * object; `undefined` when there is neither.
   */
  valueOf(parts: readonly Part[]): unknown;
}

class A2aPartsImpl implements A2aParts {
  data(value: unknown): Part {
    return {
      content: { $case: 'data', value },
      metadata: undefined,
      filename: '',
      mediaType: JSON_MEDIA_TYPE,
    };
  }

  text(value: string): Part {
    return { content: { $case: 'text', value }, metadata: undefined, filename: '', mediaType: '' };
  }

  valueOf(parts: readonly Part[]): unknown {
    for (const part of parts) {
      if (part.content?.$case === 'data') {
        return part.content.value as unknown;
      }
    }
    for (const part of parts) {
      if (part.content?.$case === 'text') {
        return this._jsonObjectOf(part.content.value);
      }
    }
    return undefined;
  }

  /** The text as a JSON object; `undefined` when it is no JSON object. */
  private _jsonObjectOf(text: string): unknown {
    try {
      const value = JSON.parse(text) as unknown;
      return typeof value === 'object' && value !== null && !Array.isArray(value)
        ? value
        : undefined;
    } catch {
      return undefined;
    }
  }
}

/** Writes and reads the parts of A2A messages. */
export const a2aParts: A2aParts = new A2aPartsImpl();
