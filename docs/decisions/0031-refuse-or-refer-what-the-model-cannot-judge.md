---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Refuse what is not a measurement, and send to review what the model never saw

## Context and Problem Statement

`/predict` read `true` as an amount of 1 and gave a decision. It rounded the probability and the threshold, so a response could show 0.1667 against 0.1667 with `approve`. And it scored the purpose `education`, which is in the published code table and in no row of the data, as if it had no effect. What does the API do with an input that it cannot judge?

## Considered Options

* Refuse what is invalid, send a valid but unseen answer to review, and show exact numbers
* Refuse unseen answers too
* Add a warning and decide by the score

## Decision Outcome

Chosen option: "Refuse what is invalid, send a valid but unseen answer to review, and show exact numbers", because the applicant with an unusual answer made no mistake, and a person can judge what the model cannot.

* Numbers must be numbers: `true`, `"1500"` and `null` get a 422. A duration is a whole number of months.
* `default_probability` and `threshold` are not rounded. The decision is `review` if the probability is at the threshold or above it, or if `unsupported_answers` is not empty. Anyone can repeat it from the response or from a log line.
* `unsupported_answers` lists the answers that were never in the training data of this model. `model_run_id` names the model, because every registry starts at version 1.
* A score that is no probability gives an error and no decision.

### Consequences

* Good, because an answer without evidence never leads to an approval by itself.
* Bad, because clients that send numbers as text, or compare rounded values, break. This needs version 2.0.0.
* Bad, because a number inside the accepted range but beyond the training data, such as a duration of 100 months, is scored without a warning. The longest loan in the data has 72.

### Confirmation

[test_serve.py](../../tests/test_serve.py), [test_release.py](../../tests/test_release.py) and `scripts/smoke.py`, which repeats the decision from the response.
