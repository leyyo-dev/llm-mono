# Changelog

## 2.0.25 (2026-12-28)

leyyo build and leyyo extract in place of the build chain and leyyo gen (cli-1087)

## 2.0.24 (2026-12-28)

the leyyo files stand in src/leyyo/ and names are FQN.of (fil.2); the system files are the ones every repository shares (tol.3.1); every lint rule of leyyo is on

## 2.0.23 (2026-12-25)

llm: an A2A agent is called only at its own origin; time limits of calls and streams

## 2.0.22 (2026-12-23)

tests: config tests take only their own keys; the Exceptionless suite reads its key from the server; a stopped mirror still lets lifecycle events out (llm-363, error-68, entity-1021)

## 2.0.21 (2026-12-23)

tests: suites against real servers record their run with vitestKit.useRealRun (site-33)

## 2.0.20 (2026-12-16)

Mistral requests end with the call's signal also after a GC (llm-287)

## 2.0.19 (2026-12-14)

Add the since records of the config keys
