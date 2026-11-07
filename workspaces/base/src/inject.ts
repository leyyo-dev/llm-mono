import { builtin, registry } from '@leyyo/core';
import type { LlmModel } from './model.ts';
import { llms, type LlmModelClass } from './pool.ts';

/** What `@InjectLlm` was given. */
interface InjectLlmOptions {
  readonly cls?: LlmModelClass<LlmModel>;
  readonly name?: string;
}

const injectLlmDef = builtin('leyyo.llm.InjectLlm', () =>
  registry.define<InjectLlmOptions>({
    fqn: 'leyyo.llm.InjectLlm',
    targets: ['accessor'],
    category: 'di',
    tags: ['llm'],
    replace: ({ cls, name }) => ({
      get: (): LlmModel => (cls === undefined ? llms.get(name) : llms.get(cls, name)),
    }),
  }),
);

/** The accessor decorator of `@InjectLlm`. */
type LlmAccessorDecorator<T> = <This>(
  target: ClassAccessorDecoratorTarget<This, T>,
  context: ClassAccessorDecoratorContext<This, T>,
) => ClassAccessorDecoratorResult<This, T>;

/**
 * Injects an LLM model of the pool, read on every access, so the order of setup and
 * bootstrap does not matter: `@InjectLlm('summary') accessor llm!: LlmModel`, typed with
 * `@InjectLlm(OpenAiLlmModel, 'summary') accessor openai!: OpenAiLlmModel`. Without a name it is
 * `default`; a missing connection, or one of another class, throws on access.
 */
export const InjectLlm = injectLlmDef.factory(
  <M extends LlmModel = LlmModel>(
    clsOrName?: LlmModelClass<M> | string,
    name?: string,
  ): LlmAccessorDecorator<M> => {
    const options: InjectLlmOptions =
      typeof clsOrName === 'string'
        ? { name: clsOrName }
        : clsOrName === undefined
          ? {}
          : { cls: clsOrName, ...(name === undefined ? {} : { name }) };
    return injectLlmDef.decorate(options) as unknown as LlmAccessorDecorator<M>;
  },
);
