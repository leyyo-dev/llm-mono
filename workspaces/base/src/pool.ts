import {
  dataSourcePools,
  DeveloperError,
  type DataSourceClass,
  type DataSourcePool,
} from '@leyyo/core';
import type { LlmBase } from './base.ts';
import { llmHooks, type LlmHook } from './hooks.ts';

/**
 * A class of LLM connections, abstract ones included. Only its prototype and name are needed, so
 * classes with a protected constructor (every driver) fit too.
 */
export type LlmBaseClass<M extends LlmBase> = DataSourceClass<M>;

/**
 * The LLMs of the process, by name (the pool of `@leyyo/core`): `get(name?)` and
 * `get(Class, name?)` throw `leyyo.llm.not-found` and `leyyo.llm.wrong-class`; `hook(...)` takes an
 * `LlmHook` or a transport of its events. A read attaches the setups left without `.attach()`
 * first.
 */
export type LlmPool = DataSourcePool<LlmBase, LlmHook>;

/** The LLMs of the process: `llms.get('summary')`. */
export const llms: LlmPool = dataSourcePools.create<LlmBase, LlmHook>({
  hooks: llmHooks,
  resetKey: 'leyyo.llm.llms',
  errors: {
    notFound: (name) =>
      new DeveloperError('leyyo.llm.not-found', 'No LLM of this name', {
        name,
        hint: 'llms.get finds only the connections set up by the application; each name is set up once, main when none is given.',
        fix: `Set the connection up at start, e.g. LlmOpenai.named('${name}').configure(LLM_OPENAI_CONFIG), or get one of the names that exist (llms.list()); use llms.find(name) when it may be missing.`,
      }),
    wrongClass: (name, expected, found) =>
      new DeveloperError('leyyo.llm.wrong-class', 'The LLM of this name is of another class', {
        name,
        expected,
        actual: found.constructor.name,
        hint: `llms.get(${expected}, name) checks the class of the connection, and "${name}" was set up with ${found.constructor.name}.`,
        fix: `Ask for the class it was set up with, llms.get(${found.constructor.name}, '${name}'), or llms.get('${name}') for an LlmBase; or set "${name}" up with ${expected}.`,
      }),
    duplicateName: (model) =>
      new DeveloperError('leyyo.llm.duplicate-name', 'An LLM of this name is already attached', {
        name: model.name,
        hint: 'A connection is found by its name (llms.get, @InjectLlm), so each name is set up once in the process.',
        fix: `Set "${model.name}" up in one place, or give the second connection another name: LlmOpenai.named('other-name').configure(...).`,
      }),
  },
});
