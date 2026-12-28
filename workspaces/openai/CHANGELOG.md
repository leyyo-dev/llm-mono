# Changelog

## 2.0.29 (2026-12-28)

leyyo build and leyyo extract in place of the build chain and leyyo gen (cli-1087)

## 2.0.28 (2026-12-28)

the leyyo files stand in src/leyyo/ and names are FQN.of (fil.2); the system files are the ones every repository shares (tol.3.1); every lint rule of leyyo is on

## 2.0.27 (2026-12-25)

llm: an A2A agent is called only at its own origin; time limits of calls and streams

## 2.0.26 (2026-12-23)

the Ollama live suites run on the catalog's 8-thread model; the suite lock and the 300 s limit are gone (llm-376)

## 2.0.25 (2026-12-23)

embedded broker: no delivery before the CONNACK, a QoS 2 publish repaired, a pod takes messages only when its three Redis connections are ready; the Ollama live suites take turns (mqtt-358, llm-369)

## 2.0.24 (2026-12-23)

tests: config tests take only their own keys; the Exceptionless suite reads its key from the server; a stopped mirror still lets lifecycle events out (llm-363, error-68, entity-1021)

## 2.0.23 (2026-12-23)

tests: real-run records in the remaining suites, a describe per server, targets that name the sandbox (site-33)

## 2.0.22 (2026-12-23)

tests: suites against real servers record their run with vitestKit.useRealRun (site-33)

## 2.0.21 (2026-12-18)

llm: presets for DeepSeek, Groq, OpenRouter, Together and xAI (llm-15)

## 2.0.20 (2026-12-14)

Add the since records of the config keys
