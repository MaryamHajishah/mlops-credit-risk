---
status: superseded by 0022
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Use a synthetic applicant as the MLflow input example

Recorded after the fact: the decision was made in commit `7689a18`.

## Context and Problem Statement

MLflow stores an input example with a model, and the export step scores it to check that the model still accepts its own input. The example is saved in the model and so in the image. Which applicant is it?

## Considered Options

* A made-up typical applicant
* A row from the data

## Decision Outcome

Chosen option: "A made-up typical applicant", because no real person's data is then stored in the model or the image. It is built from the medians and the most frequent answers in the training data.

### Consequences

* Good, because the example can be published with the image.
* Good, because export fails when the signature and the code of a model no longer agree.
* Neutral, because it is the same typical applicant that the reasons are measured against ([record 0009](0009-give-reasons-by-replacing-one-answer.md)).

### Confirmation

`test_export_scores_the_example_stored_with_the_model` and `test_export_without_an_example_fails_and_leaves_nothing_behind` in [test_train.py](../../tests/test_train.py).
