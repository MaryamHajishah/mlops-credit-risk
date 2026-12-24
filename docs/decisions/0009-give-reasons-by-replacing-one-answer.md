---
status: superseded by 0020
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Give reasons by replacing one answer with the typical value

Recorded after the fact: the decision was made in commit `7689a18`.

## Context and Problem Statement

Each decision must say which answers raised the risk, because the person who handles a `review` starts from them. Which method produces the reasons?

## Considered Options

* Replacing one answer at a time with the typical value
* SHAP

## Decision Outcome

Chosen option: "Replacing one answer at a time with the typical value", because it works for any model, adds nothing to the image and needs one extra model call per request. The typical value is the median or the most frequent category in the training data.

### Consequences

* Good, because an effect is easy to read: how much lower the default probability would be with the typical answer.
* Bad, because it ignores interactions between answers, and the effects do not have to add up to the score.
* Bad, because "typical" depends on the training data. The most common checking-account answer, "no checking", is also the lowest-risk one, so having a checking account is often a reason.
* Neutral, because the method is due for review before 1.0.0.

### Confirmation

[test_explain.py](../../tests/test_explain.py), and `test_each_decision_comes_with_its_reasons` in [test_serve.py](../../tests/test_serve.py). `make smoke` checks that the running image returns at most 3 reasons.
