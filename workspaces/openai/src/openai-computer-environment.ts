// samet-define:literal
const ITEMS = ['browser', 'mac', 'windows', 'linux', 'ubuntu'] as const;
/** The kind of computer OpenAI's computer use tool drives: a browser or a desktop. */
export type OpenaiComputerEnvironment = (typeof ITEMS)[number];
/** Every value of `OpenaiComputerEnvironment`. */
export const OpenaiComputerEnvironmentItems: readonly [
  OpenaiComputerEnvironment,
  ...OpenaiComputerEnvironment[],
] = ITEMS;
