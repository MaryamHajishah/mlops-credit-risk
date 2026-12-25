---
status: superseded by 0030
date: 2026-12-25
decision-makers: project maintainer
---

# Require evidence that the model costs less than no model

This completes [record 0003](0003-promote-on-cost-with-a-paired-bootstrap.md) and [record 0019](0019-choose-the-candidate-by-cross-validation.md), which stay accepted.

## Context and Problem Statement

The cost gate compares two numbers on the 200 held-out rows. The released model costs 0.670 there and reviewing everyone 0.700. The bootstrap of record 0003 gives only 0.62 confidence in that saving, with a 95% interval from -0.175 to 0.215. So the gate can let through a model that is cheaper by luck. What evidence does the gate need?

## Considered Options

* A second cost gate with a bootstrap on the out-of-fold predictions of the training rows
* A bootstrap on the held-out rows
* The lower number, as before

## Decision Outcome

Chosen option: "A second cost gate with a bootstrap on the out-of-fold predictions of the training rows", because every run already makes these predictions, and 800 rows can show a saving of this size.

* The better policy without a model, approving everyone or reviewing everyone, is chosen once on the training rows.
* The cost of each applicant is averaged over the 10 repeats, as in record 0019. The paired bootstrap of record 0003 then resamples applicants.
* The confidence that the model costs less must be at least 0.90: `gates.min_saving_confidence` in [params.yaml](../../params.yaml). The key is new and 0.90 is its default, so a file without it still works.
* The gate on the held-out rows stays as it is. Every run also reports the confidence there.

A bootstrap on the held-out rows would refuse almost every model. Between two real candidates, the paired standard deviation of the cost on these rows is 0.73 to 1.13. A true saving of 0.11 to 0.17 per applicant is then needed for an 80% chance to reach a confidence of 0.90.

### Consequences

* Good, because a model that is only luckily cheaper is refused, and the output says how sure the saving is.
* Bad, because the same rows chose the model and the penalty, so the figure is slightly optimistic.
* Bad, because the result was known when the gate was added: the released model saves 0.143 (0.064 to 0.217), with a confidence above 0.99. The gate was not needed to stop it, and passing it is no new evidence.
* Bad, because the bootstrap resamples applicants and does not refit the model, so the real uncertainty is larger.
* Neutral, because the saving is measured with the costs of [record 0002](0002-take-the-threshold-from-the-cost-matrix.md). [Record 0027](0027-say-what-a-review-is-assumed-to-cost.md) says what they leave out.

### Confirmation

In [test_evaluate.py](../../tests/test_evaluate.py): `test_a_clear_saving_over_no_model_passes`, `test_a_model_that_costs_more_than_no_model_fails` and `test_a_model_that_is_only_luckily_cheaper_fails`. In [test_train.py](../../tests/test_train.py): `test_a_saving_without_evidence_on_the_training_rows_is_not_registered`.
