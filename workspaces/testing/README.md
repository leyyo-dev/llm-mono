<!-- prettier-ignore-start -->
<!-- banner:start -->
```text
░██░██
░██░██
░██░██░█████████████
░██░██░██   ░██   ░██
░██░██░██   ░██   ░██
░██░██░██   ░██   ░██
░██░██░██   ░██   ░██

   ░██                        ░██   ░██
   ░██                        ░██
░████████░███████  ░███████░████████░██░████████  ░████████
   ░██  ░██    ░██░██         ░██   ░██░██    ░██░██    ░██
   ░██  ░█████████ ░███████   ░██   ░██░██    ░██░██    ░██
   ░██  ░██              ░██  ░██   ░██░██    ░██░██   ░███
    ░████░███████  ░███████    ░████░██░██    ░██ ░█████░██
                                                        ░██
                                                  ░███████
```
<!-- banner:end -->
<!-- prettier-ignore-end -->

🟩 leyyo
🟩 llm
🟩 testing
🟩 stable
🟩 node-only

🟦 typescript

🟥 x-be-component
🟥 x-mr-child

Stability: stable — follows semantic versioning from 1.0.

Runtime: Node.js only (test tooling).

# @leyyo/llm-testing

The shared tests of the llm packages, on Vitest: every package built on `@leyyo/llm` runs
them from its own test file against its own connection, so all of them keep the same behaviour.

```bash
npm install --save-dev vitest @leyyo/llm-testing
```

```ts
import { llmSuite } from '@leyyo/llm-testing';

llmSuite(2, { attach });
```

It is a test package: a dev dependency of tests only, never a dependency of production code, so
an application installed with `npm ci --omit=dev` carries neither it nor Vitest. The fakes that
need no Vitest (memory drivers and helpers) stay in `@leyyo/llm/testing`.

## Exports

- `llmSuite`: the behaviour every LLM driver must have; it sends a few short chats, checks loosely about the wording and closes the model at the end.
- `LlmSuiteLock`: a lock of the machine that test files in different processes share by name, the oldest waiter first; `exclusive` of `LlmSuiteTarget` takes it around every test of the suite, for a server that answers one request at a time (a local model on a CPU), so two files against it take turns and a test never waits behind another file's request. `timeoutMs` of the target is the limit of its tests when it is measured slow (120 s without it).
- `llmTransportCheck`: inside a test, checks that a driver reports its address to the transport policy of `@leyyo/core` (common-1660): plain `http://` off loopback refused at attach in `production`, accepted with `insecure: { reason }` and listed, loopback and `https://` untouched.

Types:

- `LlmTransportCase`: a driver under the transport check, with how to attach one of its connections.
- `LlmSuiteTarget`: what the suite runs on.
