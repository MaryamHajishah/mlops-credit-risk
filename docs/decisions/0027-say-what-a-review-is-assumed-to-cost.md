---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Say what a review is assumed to cost, and when the model is not worth using

This completes [record 0002](0002-take-the-threshold-from-the-cost-matrix.md), which keeps its threshold.

## Context and Problem Statement

In the source of the data, the cost of 1 is for classing a good customer as bad. This project turned that decision into a review by a person and kept the 1. So a review of a bad applicant costs nothing, a review of a good one costs 1, and the reviewer never errs. None of this was written down. The rows also have 30% bad applicants, because bad ones were oversampled. What does the comparison with "no model" depend on?

## Considered Options

* Keep the matrix and the threshold, and publish when the model is worth using
* Replace the matrix by assumed costs of a review
* Keep the matrix and say nothing

## Decision Outcome

Chosen option: "Keep the matrix and the threshold, and publish when the model is worth using", because no real cost of a review is known here, and an invented one would only hide the question.

Let approving a bad applicant cost `L = 5`. Let a review cost `r` in staff time for everyone, and `g` more for a good applicant. The matrix is `r = 0` and `g = 1`.

* **Threshold.** For a probability `p` of bad, approving costs `L * p` and a review costs `r + g * (1 - p)`. A review is cheaper from `p = (r + g) / (L + g)`. With the matrix that is 1/6.
* **Break-even.** Against reviewing everyone, each approval saves `r`, and `g` more for a good applicant, and each bad approval costs `L`. The model is cheaper if `P(approved and good) * g + P(approved) * r > L * P(approved and bad)`.
* **Correction.** Let `s` be the share of bad applicants in the sample and `q` the real one. If the answers of good and of bad applicants are distributed as in the sample, Bayes' rule multiplies the odds of `p` by `k = (q / (1 - q)) / (s / (1 - s))`. So the corrected probability is `k * p / (k * p + 1 - p)`.

`make audit` prints both tables, on out-of-fold decisions for the 800 training rows. Neither formula is added to the service: there is no real `r`, `g` or `q` to put in.

* The released model beats reviewing everyone if `0.36 * g + 0.40 * r > 0.22`. With `g = 0` that means `r > 0.54`, or 11% of the loss from one bad loan.
* With 5% bad applicants the released model costs 0.50 per applicant and approving everyone 0.25. With corrected probabilities the model costs 0.24. The released threshold is worse than approving everyone below about 10% bad applicants.

The same audit asks how much each answer adds. Leaving out any one of the 17 changes the cost by at most 0.03. A logistic regression on `status`, `duration` and `credit_history` alone costs 0.566, against 0.557 for the released model. It is not added as a candidate, because its ratio among good applicants by age is 0.59, and 0.63 with the penalty, against 0.81. These three answers were picked after the data had been seen.

### Consequences

* Good, because a reader can put in their own costs and see whether the model helps.
* Bad, because the case for the model now visibly rests on an assumption that nobody checked with a lender.
* Bad, because the reviewer is still assumed never to err, in every row of the tables.
* Bad, because the reweighting assumes that only the share of bad applicants differs from the sample.

### Confirmation

[test_audit.py](../../tests/test_audit.py) checks the cost, the break-even and the correction on made-up decisions, and runs the audit from start to end.

Added on 2026-12-25: the break-even of 0.54 holds only for the frozen threshold of 1/6. If a review costs 0.50 for everyone, the threshold that fits those costs is 0.10. The same out-of-fold predictions then cost 0.472, against 0.516 at 1/6 and 0.500 for reviewing everyone.
