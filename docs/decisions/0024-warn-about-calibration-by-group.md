---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Warn when the predicted risk of a group does not fit the observed risk

## Context and Problem Statement

The threshold of 1/6 is right only when the probabilities are calibrated ([record 0002](0002-take-the-threshold-from-the-cost-matrix.md)). Each run already computes the mean predicted risk and the observed bad rate of every group in the audit, but a person has to compare them. The penalty of [record 0021](0021-train-for-equal-opportunity-by-age.md) moves the predicted risk of one group on purpose. How does a run say that a group does not fit?

## Considered Options

* A warning when the difference is more than 1.96 standard errors
* A warning at a fixed limit on the difference
* A gate that blocks the release

## Decision Outcome

Chosen option: "A warning when the difference is more than 1.96 standard errors", because it takes the size of the group into account and hides nothing.

* The standard error is `sqrt(p * (1 - p) / n)`. Here `p` is the mean predicted risk of the group and `n` its size. The observed bad rate is compared with `p`, in both directions.
* The groups and the out-of-fold predictions are those of the audit. A group under 50 applicants is shown and not judged ([record 0018](0018-audit-only-groups-the-data-can-recover.md)).
* The warnings are published next to the ones on approval ratios: in the output of the run, an MLflow tag, `runs.jsonl` and the job summary. They never block a release.
* The rule was fixed before it was applied to the groups. Their predicted and observed risks were already published in RESULTS.md.

Why the other options were refused:

* A fixed limit treats a group of 60 like a group of 600. It would flag noise in the small one, or miss a clear difference in the large one.
* A gate would block every model with the penalty of record 0021, which accepts a difference in calibration for a smaller gap in approval.

### Consequences

* Good, because a difference no longer depends on a person who looks.
* Bad, because each group is tested by itself: about one well calibrated group in twenty is flagged by chance.
* Bad, because it is a screen and no proof. The formula treats applicants as independent and takes the predictions as given, although they come from models fitted to the same sample.
* Bad, because a large group can be flagged for a small difference, and a small group can hide a large one.
* Bad, because only the mean of a group is checked. A group can fit on average and still be wrong for its low and high risks.

### Confirmation

`test_a_badly_calibrated_group_is_a_warning` and `test_a_calibration_warning_needs_a_judged_group_and_a_clear_difference` in [test_evaluate.py](../../tests/test_evaluate.py), and `test_a_calibration_warning_never_blocks` in [test_train.py](../../tests/test_train.py). `train` in CI compares the figures with RESULTS.md.
