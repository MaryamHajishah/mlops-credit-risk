---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Say what the evidence for a saving is, and what it is not

This supersedes [record 0028](0028-require-evidence-that-the-model-beats-no-model.md). The gate itself does not change.

## Context and Problem Statement

Record 0028 says that a model that is only luckily cheaper is refused, and calls the bootstrap figure a confidence. Neither holds. The same folds choose the model, choose its penalty and supply the saving, and every release looked at the same 200 held-out rows. What may the project say about its savings?

## Considered Options

* Keep the gate, and describe the figure as what it is
* A gate on the whole selection, repeated in outer folds
* No gate

## Decision Outcome

Chosen option: "Keep the gate, and describe the figure as what it is", because it still stops a model without a clear saving in development, and costs nothing.

* The figure is the share of resamples of the applicants with a positive saving, for models that are already chosen and fitted. It is not the probability that a saving is real.
* The gate does not promise to refuse a lucky model.
* The held-out rows are a regression check: they show that a change broke something. They are not fresh evidence.
* `python -m credit_risk.audit --nested` repeats the whole selection in outer folds, and [RESULTS.md](../../RESULTS.md#the-whole-selection-in-outer-folds-make-audit) publishes what it gives.
* The setting keeps its name, `gates.min_saving_confidence`, because renaming it would break settings files for a word.

A gate in outer folds would take minutes in each run and would judge the procedure, not the model that is released.

### Consequences

* Good, because the documents no longer promise more than the numbers show.
* Bad, because nothing here shows that the released model saves money on new applicants. That needs new data.

### Confirmation

[test_evaluate.py](../../tests/test_evaluate.py) checks the gate with broken, missing, small and clear savings. A person checks the wording.
