---
status: superseded by 0018
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Keep protected attributes out of the model and audit by group

Recorded after the fact: the decision was made in commit `70ddd7f`.

## Context and Problem Statement

The dataset contains sex with marital status (`personal_status`), age and foreign-worker status. These are the protected attributes here. How does the pipeline treat them?

## Considered Options

* Excluded from the model and audited by group
* Excluded only

## Decision Outcome

Chosen option: "Excluded from the model and audited by group", because removing a column does not remove its proxies, so the audit has to stay.

### Consequences

* Good, because the configuration, the training features and the API all refuse the three attributes.
* Good, because leaving them out costs about 0.004 cross-validated ROC AUC, well inside the noise ([MODEL_CARD.md](../../MODEL_CARD.md#fairness)).
* Bad, because the audit by sex is not valid. `evaluate.py` takes sex from `personal_status`, and the maintainers of the corrected dataset state that sex cannot be recovered from that variable: single men and non-single women share a code ([UCI, South German Credit](https://archive.ics.uci.edu/dataset/522/south+german+credit)). Those figures must not be used until the data is corrected.
* Bad, because proxies remain: the approval ratio by age is 0.66. It is reported and does not block a release.

### Confirmation

`test_protected_attributes_are_not_model_inputs` in [test_train.py](../../tests/test_train.py), `test_protected_attributes_cannot_be_included_by_mistake` in [test_data.py](../../tests/test_data.py) and `test_a_model_that_needs_protected_attributes_is_not_served` in [test_serve.py](../../tests/test_serve.py). Each training run logs `fairness_audit.json`. These checks show that the attributes stay out; none of them shows that the audit groups are valid.
