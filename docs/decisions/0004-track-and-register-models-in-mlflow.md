---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Track and register models in MLflow with SQLite and a champion alias

Recorded after the fact: the decision was made in commit `34d6c99`.

## Context and Problem Statement

Each training run must be recorded, and the service must know which registered version to serve. Where do runs and versions live, and how is the served version marked?

## Considered Options

* MLflow with a SQLite store and a `champion` alias
* A tracking server instead of SQLite
* Registry stages instead of an alias

## Decision Outcome

Chosen option: "MLflow with a SQLite store and a `champion` alias". SQLite is enough because there is one developer, and `MLFLOW_TRACKING_URI` can point at a server without code changes. The alias is used because stages are deprecated in MLflow, and an alias moves in one step and rolls back the same way.

### Consequences

* Good, because no server has to run for training, tests or CI.
* Good, because versions are kept, so a rollback is one command ([README.md](../../README.md#how-a-model-gets-released)).
* Bad, because the registry in CI starts empty on every run, so CI cannot compare models across releases.
* Neutral, because a shared registry needs a tracking server, which has not been tested ([RESULTS.md](../../RESULTS.md#not-run)).

### Confirmation

`test_first_model_to_pass_the_gates_becomes_champion` and `test_a_registry_error_never_promotes` in [test_train.py](../../tests/test_train.py). `alias: champion` in [params.yaml](../../params.yaml) and the default `MLFLOW_TRACKING_URI` in the [Makefile](../../Makefile).
