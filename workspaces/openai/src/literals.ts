// The literals of the package get their FQNs here (the literal files hold only their
// lists): their texts are under these FQNs, and they are `literal` stereotypes.
import { defineLiteral } from '@leyyo/core';
import { OpenaiApiItems } from './openai-api.ts';
import { OpenaiComputerEnvironmentItems } from './openai-computer-environment.ts';
import { OpenaiPresetItems } from './openai-preset.ts';

defineLiteral(OpenaiApiItems, 'leyyo.llm.openai.OpenaiApi');
defineLiteral(OpenaiComputerEnvironmentItems, 'leyyo.llm.openai.OpenaiComputerEnvironment');
defineLiteral(OpenaiPresetItems, 'leyyo.llm.openai.OpenaiPreset');
