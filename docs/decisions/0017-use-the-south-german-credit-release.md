---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Use the South German Credit release

## Context and Problem Statement

The pipeline trains on the Statlog copy of German Credit (OpenML `credit-g`). Its coding information has severe errors, as the UCI page of the corrected release says ([UCI dataset 522](https://archive.ics.uci.edu/dataset/522/south+german+credit)). The rows are nearly the same: 990 of the 1,000 match a row of the corrected release on duration, amount, age and class. The labels are not. The 389 matched rows labelled "no checking" are applicants with 200 DM or more in the account, or a salary paid into it for at least a year. The 273 labelled "<0" have no checking account. A reason that the API gives today can therefore be false. Which data does the pipeline use?

## Considered Options

* South German Credit, UCI dataset 522
* The Statlog copy with the corrected labels mapped on
* The Statlog copy unchanged

## Decision Outcome

Chosen option: "South German Credit, UCI dataset 522", because it has the maintainers' corrected codes, a published code table and a clear licence (CC BY 4.0). Mapping the labels ourselves would leave the 10 rows that differ and add a step that nobody has published or reviewed.

The columns take the English names of the maintainers' R script. The labels are those of the code table. Installment rate, present residence, number of credits and people liable are discretised scores in the source, so they become categories. Only duration, amount and age stay numeric.

The model types, their hyperparameters, the costs, the gates, the promotion rule, the seed and the split size do not change.

### Consequences

* Good, because each input, reason and group means what its label says.
* Good, because the download checks the SHA-256 of the published file, and training still checks the SHA-256 of the parsed data.
* Bad, because the API contract breaks: field names and accepted values change, and four numeric fields become categories.
* Bad, because a model trained on the old columns cannot score the new ones. The new models get a registry name of their own, `credit-risk-sgc`, and models under the old name cannot be compared with them.
* Bad, because all numbers change. Other rows are held out too, so the old and new hold-out figures do not compare. Figures in records 0002, 0003, 0006 and 0009 are from the earlier data, and so is what record 0009 says about the "no checking" answer.
* Neutral, because the corrected data is as old, as small and as heavily oversampled as before. See the [datasheet](../datasheet.md).

### Confirmation

[test_data.py](../../tests/test_data.py) compares every label in [schema.py](../../src/credit_risk/schema.py) with a copy of the code table, decodes sample codes and refuses a file with the wrong hash.
