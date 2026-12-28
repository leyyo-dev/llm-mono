# Changelog

## 2.0.9 (2026-12-28)

leyyo build and leyyo extract in place of the build chain and leyyo gen (cli-1087)

## 2.0.8 (2026-12-28)

the leyyo files stand in src/leyyo/ and names are FQN.of (fil.2); the system files are the ones every repository shares (tol.3.1); every lint rule of leyyo is on

## 2.0.7 (2026-12-25)

llm: an A2A agent is called only at its own origin; time limits of calls and streams

## 2.0.6 (2026-12-23)

the Ollama live suites run on the catalog's 8-thread model; the suite lock and the 300 s limit are gone (llm-376)

## 2.0.5 (2026-12-23)

embedded broker: no delivery before the CONNACK, a QoS 2 publish repaired, a pod takes messages only when its three Redis connections are ready; the Ollama live suites take turns (mqtt-358, llm-369)

## 2.0.4 (2026-12-14)

Mark the Node.js-only packages: the node-only keyword and the runtime line of the README (key.1.8)
