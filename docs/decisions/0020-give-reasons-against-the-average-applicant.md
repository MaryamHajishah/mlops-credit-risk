---
status: accepted
date: 2026-12-24
decision-makers: project maintainer
---

# Give reasons against the average applicant

Supersedes [record 0009](0009-give-reasons-by-replacing-one-answer.md).

## Context and Problem Statement

Record 0009 compares each answer with the most common one. The most common account status is also the one with the lowest risk, so every other status could become a reason, even one that is better than average. What should an answer be compared with?

## Considered Options

* The average over all applicants
* The SHAP library
* The typical value, as before

## Decision Outcome

Chosen option: "The average over all applicants", because a reason then means that the answer raises the risk above the average, and it needs no new library in the image.

* An answer is replaced by every value of its distribution in the training data, and the log-odds of default are averaged with the training shares as weights. The effect is the applicant's log-odds minus that average.
* The model stores the distributions: the share of each category, and 20 equally weighted quantile midpoints for each number. It stores no applicant row.
* Up to 3 answers with a positive effect are returned, largest first. `effect` is the difference in default probability between the applicant's log-odds and the log-odds without that effect, which keeps the order the same on both scales.
* `typical` leaves the response, because there is no single value to compare with any more. This breaks the API contract.

### Link to SHAP

For a model that adds up its answers on the log-odds scale, such as the logistic regression, this effect equals the exact SHAP value for features treated as independent: the coefficient times the distance from the mean. The link has limits:

* It is exact only for an additive model, on the log-odds scale, with features treated as independent. For a number, the mean is the mean of the 20 stored points.
* For gradient boosting the method leaves out interactions between answers, so the effects differ from SHAP values and do not have to add up to the score.
* Real answers depend on each other. A replaced answer can make a combination that no applicant has.
* A reason says what moved the model. It does not say what causes default.

### Consequences

* Good, because an answer that is average or better is never a reason.
* Good, because it works for any model that returns a probability, and still needs one call to the model per request.
* Bad, because that call scores about 100 rows instead of up to 18.
* Bad, because clients that read `typical` have to change.
* Neutral, because the made-up typical applicant stays as the MLflow input example ([record 0010](0010-use-a-synthetic-input-example.md)), and reasons no longer use it.
* Neutral, because a model without the stored distributions still serves, with no reasons.

### Confirmation

[test_explain.py](../../tests/test_explain.py) compares the effect of every answer with the value computed from the coefficients of a logistic regression, and checks that an account status that is average or better is not a reason. `test_each_decision_comes_with_its_reasons` in [test_serve.py](../../tests/test_serve.py) checks the response.
