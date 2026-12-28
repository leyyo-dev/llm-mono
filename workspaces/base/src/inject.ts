import { builtin, connections, registry } from '@leyyo/core';
import type { LlmBase } from './base.ts';
import { llms, type LlmBaseClass } from './pool.ts';
import { FQN } from './leyyo/namespace.ts';

/** What `@InjectLlm` was given. */
interface InjectLlmOptions {
  readonly cls?: LlmBaseClass<LlmBase>;
  readonly name?: string;
}

const injectLlmDef = builtin(FQN.of('InjectLlm'), () =>
  registry.define<InjectLlmOptions, 'accessor'>({
    fqn: FQN.of('InjectLlm'),
    targets: ['accessor'],
    category: 'di',
    tags: ['llm'],
    replace: ({ cls, name }) => ({
      get(this: object): LlmBase {
        const model = cls === undefined ? llms.get(name) : llms.get(cls, name);
        // The class that injects it uses it (`usedBy` of /infra/ready).
        connections.find('llm', model.name)?.use(this.constructor.name);
        return model;
      },
    }),
  }),
);

/** The accessor decorator of `@InjectLlm`. */
type LlmAccessorDecorator<T> = <This>(
  target: ClassAccessorDecoratorTarget<This, T>,
  context: ClassAccessorDecoratorContext<This, T>,
) => ClassAccessorDecoratorResult<This, T>;

/**
 * Injects an LLM connection of the pool, read on every access, so the order of setup and
 * bootstrap does not matter: `@InjectLlm('summary') accessor llm!: LlmBase`, typed with
 * `@InjectLlm(LlmOpenai, 'summary') accessor openai!: LlmOpenai`. Without a name it is
 * `main`; a missing connection, or one of another class, throws on access.
 */
export const InjectLlm = injectLlmDef.factory(
  <M extends LlmBase = LlmBase>(
    clsOrName?: LlmBaseClass<M> | string,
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
