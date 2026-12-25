# ML Test Score

Version 2.0.0 against the 28 tests of [The ML Test Score](https://research.google.com/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf) (Breck et al., 2017). A self-assessment of 25 December 2026 that nobody outside has checked.

A test that a system runs repeatedly gives 1 point, one that is done by hand and documented 0.5. A partly covered test counts as not done. A test that needs live traffic or repayment outcomes is not applicable, and does not count as passed. A point says that a test is carried out, not that its result is good: Data 2 and Model 7 report problems. The final score is the lowest section.

## Result

| Section | Points |
|---|---|
| Features and data | 3.5 |
| Model development | 2 |
| ML infrastructure | 4.5 |
| Monitoring | 3 |
| **Final score, the lowest section** | **2** |

The paper reads a score above 1 and up to 2 as a first pass at production that needs more work. Goal G7 in [standards.md](standards.md) asks for more than 2 and is **not met**. Versions 1.0.0 and 1.1.0 claimed 2.5, with half a point for Model 6 that the rule above does not allow.

## Features and data

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Data 1: Feature expectations are captured in a schema | automated | 1 | [schema.py](../src/credit_risk/schema.py), checked before each training |
| Data 2: All features are beneficial | by hand | 0.5 | `make audit` leaves out one at a time ([results](../RESULTS.md#what-each-answer-adds-make-audit)). Ten of the 17 can go without a higher cost |
| Data 3: No feature's cost is too much | not done | 0 | Never looked at |
| Data 4: Features adhere to meta-level requirements | automated | 1 | Settings or a model that would use a protected attribute are refused ([config.py](../src/credit_risk/config.py), [test_serve.py](../tests/test_serve.py)) |
| Data 5: The data pipeline has appropriate privacy controls | not done | 0 | Partly covered. The prediction log has no retention rule, and no way to delete one person |
| Data 6: New features can be added quickly | not done | 0 | Never measured |
| Data 7: All input feature code is tested | automated | 1 | [test_data.py](../tests/test_data.py) |

## Model development

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Model 1: Model specs are reviewed and submitted | not done | 0 | No second person reviews. The project has one maintainer |
| Model 2: Offline and online metrics correlate | not applicable | | No live use |
| Model 3: All hyperparameters have been tuned | not done | 0 | Only the fairness penalty is searched |
| Model 4: The impact of model staleness is known | not applicable | | Needs newer data with outcomes |
| Model 5: A simpler model is not better | automated | 1 | Each run compares three candidates and takes the simplest that is good enough |
| Model 6: Model quality is sufficient on important data slices | not done | 0 | Partly covered. Each run tests calibration by protected group and flags three of six ([results](../RESULTS.md#calibration-by-group-make-pipeline)). Slices by purpose, amount or duration are not measured, and no slice is compared with the previous model |
| Model 7: The model is tested for considerations of inclusion | automated | 1 | Each run compares approval rates by group. Two warnings at the moment. Sex cannot be tested with this data |

## ML infrastructure

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Infra 1: Training is reproducible | automated | 1 | CI trains from scratch and compares the decimals in RESULTS.md, not the model files bit by bit |
| Infra 2: Model specs are unit tested | automated | 1 | [test_penalty.py](../tests/test_penalty.py), [test_select.py](../tests/test_select.py), [test_config.py](../tests/test_config.py) |
| Infra 3: The ML pipeline is integration tested | automated | 1 | CI runs it on the real data, from the download to a Kubernetes cluster |
| Infra 4: Model quality is validated before serving | automated | 1 | Gates, then the comparison with the released model ([test_train.py](../tests/test_train.py), [test_restore.py](../tests/test_restore.py)) |
| Infra 5: The model is debuggable | by hand | 0.5 | The effect of each answer for one applicant ([results](../RESULTS.md#reasons)). No tool shows each step |
| Infra 6: Models are canaried before serving | not done | 0 | The exact model scores a made-up applicant first, but none gets a small share of live traffic |
| Infra 7: Serving models can be rolled back | not done | 0 | Partly covered. The tests run the command of the [runbook](runbook.md#roll-back) for a registry. CI has a step that goes back to an earlier image, and it has not passed on `main` yet |

## Monitoring

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Monitor 1: Dependency changes result in notification | automated | 1 | [Dependabot](../.github/dependabot.yml) opens a pull request, and a changed data file stops the download |
| Monitor 2: Data invariants hold for inputs | automated | 1 | Training and the API check the same schema |
| Monitor 3: Training and serving are not skewed | by hand | 0.5 | One code path. Logged inputs were compared with the training data once ([results](../RESULTS.md#drift)) |
| Monitor 4: Models are not too stale | not done | 0 | Nothing reports the age of the served model |
| Monitor 5: Models are numerically stable | not done | 0 | Partly covered. An invalid score is counted and gives no decision. No bounds on the weights and no alerts during training |
| Monitor 6: Computing performance has not regressed | by hand | 0.5 | Response times are in the [results](../RESULTS.md#reasons) and `/metrics`, but no alert uses them |
| Monitor 7: Prediction quality has not regressed | not applicable | | Needs repayment outcomes |

What would raise the score: a review of each model by a second person, or quality by purpose, amount and duration against the previous model.
