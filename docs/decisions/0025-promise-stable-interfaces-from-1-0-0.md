---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Say what version 1.0.0 promises, and what it does not

## Context and Problem Statement

[Record 0013](0013-use-semver-changelog-and-conventional-commits.md) uses SemVer, where version 1.0.0 stands for a stable public interface. It names the API contract and the model format, and does not mention settings, metrics or commands. What stays stable from 1.0.0 on?

## Considered Options

* A named list of interfaces
* Only the API contract and the model format, as in record 0013
* Staying below 1.0.0

## Decision Outcome

Chosen option: "A named list of interfaces", because a user can then check whether an update can break something. From 1.0.0, each of these changes incompatibly only with a new major version:

* the request and the response of `/predict`
* the names of the metrics at `/metrics`
* the keys of `params.yaml`
* the `make` targets
* the model format, as in record 0013

A compatible addition, such as a new metric or a new optional key, raises the minor version. The rest of the table in record 0013 stays valid.

Version 1.0.0 does not promise:

* fitness for real lending. The project is a demonstration on 1,000 rows from 1973 to 1975
* that a goal in [standards.md](../standards.md) is met. A goal that is partly met stays so
* a stable model. A new default model with other decisions raises the minor version
* stable Python modules, MLflow tags, log lines or files in `dist/`

### Consequences

* Good, because the version number says something about each interface that a user or an operator depends on.
* Bad, because renaming a metric or a setting now costs a major version.
* Bad, because "1.0.0" can be read as "ready for production". The README says on its first screen that it is not.

### Confirmation

Review of each pull request. The tests use the fields of `/predict`, several metric names and the keys of `params.yaml`, and CI runs several of the `make` targets, but no test compares them with a fixed list.
