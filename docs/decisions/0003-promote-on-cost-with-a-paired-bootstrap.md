---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Promote a challenger on cost, with a paired bootstrap

Recorded after the fact: the decision was made in commit `70ddd7f`.

## Context and Problem Statement

A model that passes the gates is registered as a challenger. The first version promoted it when its stored ROC AUC was higher than the champion's. On 200 held-out rows, ROC AUC differences between these models are noise: +0.001 with a standard deviation of 0.019 over 50 splits. What evidence should move the `champion` alias?

## Considered Options

* Cost per applicant, compared with a paired bootstrap
* A higher ROC AUC

## Decision Outcome

Chosen option: "Cost per applicant, compared with a paired bootstrap", because cost is what the decisions are judged on, and the bootstrap shows whether a saving is more than noise. Both models are scored on the same held-out rows, and the alias moves at a confidence of 0.90 or more.

### Consequences

* Good, because a tie is not an improvement: a copy of the champion gets a confidence of 0 and is not promoted.
* Good, because the champion is scored again on the current rows, so a metric stored by an older run is never compared.
* Bad, because every candidate is judged on the same 200 rows, so after many candidates the champion is partly fitted to them.
* Bad, because with 200 rows a small real improvement can be refused.

### Confirmation

`test_bootstrap_confidence` in [test_evaluate.py](../../tests/test_evaluate.py), and in [test_train.py](../../tests/test_train.py) the tests on a copy, a worse model, a clearly better model and a registry error. In `make pipeline`, gradient boosting is refused with a confidence of 0.37.
