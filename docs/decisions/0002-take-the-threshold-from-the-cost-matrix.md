---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Take the decision threshold from the cost matrix

Recorded after the fact: the decision was made in commit `70ddd7f`.

## Context and Problem Statement

The model returns a probability of default, and the API has to turn it into `approve` or `review`. The dataset comes with a cost matrix: approving an applicant who defaults costs 5, and sending a good applicant to review costs 1. Which threshold separates the two decisions?

## Considered Options

* Threshold `1 / (1 + 5)` from the cost matrix
* The usual 0.50
* A threshold tuned on data

## Decision Outcome

Chosen option: "Threshold `1 / (1 + 5)` from the cost matrix", because it needs no fitting and follows from the costs when the probabilities are calibrated.

### Consequences

* Good, because on the 200 held-out rows it costs 0.575 per applicant, against 0.755 at 0.50 and 0.700 for reviewing everyone.
* Good, because over 50 random splits it was cheaper than 0.50 every time ([RESULTS.md](../../RESULTS.md)).
* Good, because the threshold is stored inside the model, so serving uses the one from training.
* Bad, because it is right only if the probabilities are calibrated. Calibration is checked through the Brier score only.
* Neutral, because a new cost matrix gives a new threshold and needs a new training run.

### Confirmation

`test_threshold_comes_from_the_costs` in [test_evaluate.py](../../tests/test_evaluate.py) and `test_the_decision_uses_the_threshold_stored_with_the_model` in [test_serve.py](../../tests/test_serve.py). `make audit` prints the cost of each policy.
