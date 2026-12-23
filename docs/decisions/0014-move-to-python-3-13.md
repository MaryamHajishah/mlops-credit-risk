---
status: proposed
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Move to Python 3.13

## Context and Problem Statement

The project runs on Python 3.12: `.python-version`, `uv.lock` and the Dockerfile agree on it. Dependabot proposed `python:3.13-slim` in pull request [#1](https://github.com/MaryamHajishah/mlops-credit-risk/pull/1), which changed the Dockerfile only. Its `test` and `train` jobs passed, but they still ran on the version in `.python-version`, so they say nothing about 3.13. Its `image` job failed at the vulnerability scan. Dependabot now ignores new Python versions. Does the project move to 3.13?

## Considered Options

* Move to Python 3.13
* Stay on Python 3.12

## Decision Outcome

No option has been chosen. To be checked first:

* `.python-version`, `uv.lock` and the Dockerfile move together, in one pull request. The dev container image names a Python version too.
* Every locked package installs on 3.13 from `uv sync --locked`.
* `test`, `train` and `image` pass, and the numbers in [RESULTS.md](../../RESULTS.md) stay the same or are updated.

### Consequences

* If the project moves, CI trains and exports the champion on the new version, because its registry starts empty on every run.
* If it stays, Dependabot keeps updating the digest of the 3.12 image.

### Confirmation

To be written with the decision. The hold is the `python` entry under `ignore` in [dependabot.yml](../../.github/dependabot.yml).
