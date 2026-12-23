---
status: proposed
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Move to pandas 3

## Context and Problem Statement

`pyproject.toml` holds pandas below 3. Dependabot proposed 3.1.2 in pull request [#5](https://github.com/MaryamHajishah/mlops-credit-risk/pull/5), and the `test` job of run [48647258341](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/48647258341) failed with 5 failed and 71 passed. The failing tests are all in [test_data.py](../../tests/test_data.py):

* `test_bad_value_is_rejected[duration-None-duration]`
* `test_bad_value_is_rejected[housing-None-housing]`
* `test_an_empty_cell_in_the_csv_reaches_validation[duration]`
* `test_an_empty_cell_in_the_csv_reaches_validation[housing]`
* `test_text_in_a_numeric_column_reaches_validation`

All five stop with `TypeError: sequence item 0: expected str instance, float found`, raised in `validate()` in [validate.py](../../src/credit_risk/validate.py) while it joins examples of the failed values into the error message. Does the project move to pandas 3?

## Considered Options

* Move to pandas 3
* Stay on pandas 2

## Decision Outcome

No option has been chosen. To be checked first:

* `validate()` reports a missing value as text on pandas 3, and the five tests pass unchanged.
* The SHA-256 of the parsed data stays the same. It is computed from a CSV that pandas writes.
* `train` and `image` pass. Both were skipped in that run, so nothing is known about them.

### Consequences

* If the project moves, the bound in `pyproject.toml` and `uv.lock` change together.
* If it stays, updates within pandas 2 continue.

### Confirmation

To be written with the decision. The hold is the `pandas` entry under `ignore` in [dependabot.yml](../../.github/dependabot.yml).
