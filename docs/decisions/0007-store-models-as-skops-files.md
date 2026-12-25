---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Store models as skops files with an allow-list of types

Recorded after the fact: the decision was made in commit `70ddd7f`.

## Context and Problem Statement

A trained scikit-learn pipeline is saved in the registry and loaded by the API. Loading a pickle can run code. In which format is a model stored?

## Considered Options

* skops files with an allow-list of types
* pickle

## Decision Outcome

Chosen option: "skops files with an allow-list of types", because skops only loads the types that are allowed. The list is kept in this repository and not in the model file, so a tampered file cannot extend it.

### Consequences

* Good, because the API refuses a model that was saved as a pickle.
* Bad, because a new estimator can need a new entry in `TRUSTED_TYPES` in [registry.py](../../src/credit_risk/registry.py). Gradient boosting already needs one.
* Bad, because the promotion step still loads the champion with `mlflow.sklearn.load_model()`, which trusts the list written inside the model file. Only `load_pipeline()`, which the API uses, applies the list from this repository.
* Neutral, because a saved model is still only safe to load with the scikit-learn minor version that wrote it ([record 0016](0016-move-to-a-newer-scikit-learn.md)).

### Confirmation

`test_a_pickled_model_is_not_served` in [test_serve.py](../../tests/test_serve.py).

25 December 2026: the gap in the promotion step was closed in version 0.6.0. It loads the champion with `load_pipeline()`, see `test_promotion_refuses_a_champion_with_a_type_outside_the_list` in [test_registry.py](../../tests/test_registry.py).
