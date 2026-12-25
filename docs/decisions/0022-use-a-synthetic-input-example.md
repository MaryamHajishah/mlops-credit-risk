---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Use a synthetic applicant as the MLflow input example, and only for that

Supersedes [record 0010](0010-use-a-synthetic-input-example.md). The decision is the same. One of its consequences stopped being true.

## Context and Problem Statement

MLflow stores an input example with a model, and the export step scores it to check that the model still accepts its own input. The example is saved in the model and so in the image. Which applicant is it?

Record 0010 also says that reasons are measured against this applicant. Since [record 0020](0020-give-reasons-against-the-average-applicant.md) they are measured against the average over all applicants, so a reader of record 0010 is misled.

## Considered Options

* A made-up typical applicant
* A row from the data

## Decision Outcome

Chosen option: "A made-up typical applicant", because no real person's data is then stored in the model or the image. It is built from the medians and the most frequent answers in the training data.

### Consequences

* Good, because the example can be published with the image.
* Good, because export fails when the signature and the code of a model no longer agree.
* Neutral, because the example has no part in the reasons. They use the distribution of each answer, which the model stores separately (record 0020).

### Confirmation

`test_export_scores_the_example_stored_with_the_model` and `test_export_without_an_example_fails_and_leaves_nothing_behind` in [test_train.py](../../tests/test_train.py). For the reasons, [test_explain.py](../../tests/test_explain.py).
