---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Use SemVer, Keep a Changelog and Conventional Commits

## Context and Problem Statement

Versions 0.1.0 and 0.2.0 were never tagged and had no changelog. A reader could not tell what changed or whether an update is safe. How are versions, changes and commits written down?

## Considered Options

* SemVer 2.0.0, Keep a Changelog 1.1.0 and Conventional Commits 1.0.0
* No fixed convention, as before

## Decision Outcome

Chosen option: "SemVer 2.0.0, Keep a Changelog 1.1.0 and Conventional Commits 1.0.0", because they are published conventions that say what a version, a changelog entry and a commit message mean.

| Part of the version | Raised for |
|---|---|
| Major | a breaking change to the API contract or the model format |
| Minor | a new capability or a changed default model |
| Patch | fixes and updates |

### Consequences

* Good, because the version number tells a user of the API whether an update can break them.
* Good, because Dependabot writes its commits in the same format (`commit-message` in [dependabot.yml](../../.github/dependabot.yml)).
* Bad, because the version is written in three files by hand: `pyproject.toml`, `uv.lock` and `src/credit_risk/serve.py`.
* Neutral, because SemVer allows any change while the major version is 0. Here, a breaking change before 1.0.0 raises the minor version.

### Confirmation

Review of each pull request against the Definition of Done in [CONTRIBUTING.md](../../CONTRIBUTING.md#definition-of-done). No automated check exists for the commit format or for the three version numbers.

25 December 2026: since version 0.6.0 the version numbers are checked by `test_every_file_has_the_same_version` in [test_documents.py](../../tests/test_documents.py). The commit format still has no automated check.
