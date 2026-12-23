---
status: proposed
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Move to a newer scikit-learn minor version

## Context and Problem Statement

`pyproject.toml` holds scikit-learn at 1.7, because a saved model loads safely only with the minor version that wrote it. An upgrade is therefore a model change and needs a retrain. Does the project move to a newer minor version?

## Considered Options

* Move to a newer minor version and retrain
* Stay on 1.7

## Decision Outcome

No option has been chosen. To be checked first:

* All candidates are retrained, and the gates and the promotion rule run unchanged.
* The skops allow-list in [registry.py](../../src/credit_risk/registry.py) still covers the saved types.
* What happens to a champion saved with 1.7: promotion loads it again to compare it with the challenger.
* The numbers in [RESULTS.md](../../RESULTS.md) and [MODEL_CARD.md](../../MODEL_CARD.md) are updated.

### Consequences

* If the project moves, older registered versions are no longer safe to load for a rollback.
* If it stays, patch updates within 1.7 continue.

### Confirmation

To be written with the decision. The hold is the `scikit-learn` entry under `ignore` in [dependabot.yml](../../.github/dependabot.yml).
