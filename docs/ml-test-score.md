# ML Test Score

An assessment of version 1.1.0 against the 28 tests of [The ML Test Score](https://research.google.com/pubs/archive/aad9f93b86b7addfea4c419b9100c6cdd26cacea.pdf) (Breck, Cai, Nielsen, Salib and Sculley, 2017). The project made it itself on 25 December 2026. Nobody outside the project has checked it.

## How it is scored

The paper gives half a point for a test that is done by hand, with the results documented and shared, and a full point when a system runs it automatically and repeatedly. The points are added up in each of four sections, and the final score is the lowest section.

| Verdict here | Points |
|---|---|
| automated | 1 |
| by hand | 0.5 |
| not done | 0 |
| not applicable | none, and it does not count as passed |

A test that needs live traffic or repayment outcomes is not applicable, because this project has neither. A test that is only partly covered counts as not done. A point says that the test is carried out, and not that its result is good: Model 6 and Model 7 both report a gap.

## Result

| Section | Points |
|---|---|
| Features and data | 3.5 |
| Model development | 2.5 |
| ML infrastructure | 4.5 |
| Monitoring | 3 |
| **Final score, the lowest section** | **2.5** |

The paper reads a score above 2 and up to 3 as "Reasonably tested, but it's possible that more of those tests and procedures may be automated."

The result is close. Model development is above 2 only because of the half point for Model 6. A reader who thinks that a table in RESULTS.md is not enough for it gets 2.0, and goal G7 in [standards.md](standards.md) would then not be met.

## Features and data

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Data 1: Feature expectations are captured in a schema | automated | 1 | [schema.py](../src/credit_risk/schema.py) lists every column with its accepted values. [validate.py](../src/credit_risk/validate.py) checks it before each training, and [test_data.py](../tests/test_data.py) checks the checks |
| Data 2: All features are beneficial | by hand | 0.5 | The paper asks for the value each feature adds, and names leaving out one at a time as a way to measure it. `make audit` does that for all 17, and [RESULTS.md](../RESULTS.md#what-each-answer-adds-make-audit) has the table. A person starts it, so this is not the full point. The result is not good: ten of the 17 can be left out, one at a time, without a higher cost |
| Data 3: No feature's cost is too much | not done | 0 | All 17 answers come from one form. What each of them costs to collect or to keep was never looked at |
| Data 4: Features adhere to meta-level requirements | automated | 1 | Settings that let a protected attribute in are refused ([config.py](../src/credit_risk/config.py)), and so is a model that needs one (`test_a_model_that_needs_protected_attributes_is_not_served` in [test_serve.py](../tests/test_serve.py)) |
| Data 5: The data pipeline has appropriate privacy controls | not done | 0 | Parts exist: no applicant row is committed or stored in a model, errors do not repeat a value, and only its owner can read a new prediction log. There is no retention rule for that log and no way to delete one person from it or from a model |
| Data 6: New features can be added quickly | not done | 0 | The time was never measured |
| Data 7: All input feature code is tested | automated | 1 | Every label is compared with the published code table, and decoding and loading are tested in [test_data.py](../tests/test_data.py). CI runs the tests on every pull request |

## Model development

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Model 1: Model specs are reviewed and submitted | not done | 0 | Every specification is in the repository and arrives by pull request, but no pull request has a review by a second person. The project has one maintainer |
| Model 2: Offline and online metrics correlate | not applicable | | There is no live use to compare with |
| Model 3: All hyperparameters have been tuned | not done | 0 | Only the fairness penalty is searched ([select.py](../src/credit_risk/select.py)). `C` and the settings of gradient boosting are fixed in [params.yaml](../params.yaml) |
| Model 4: The impact of model staleness is known | not applicable | | It needs newer data with outcomes. All credits here are from 1973 to 1975 |
| Model 5: A simpler model is not better | automated | 1 | Each run of `make pipeline`, in CI too, compares the base rate, logistic regression and gradient boosting, and takes the simplest that is good enough ([record 0019](decisions/0019-choose-the-candidate-by-cross-validation.md)) |
| Model 6: Model quality is sufficient on important data slices | by hand | 0.5 | Each run compares predicted and observed risk by protected group and publishes a warning ([record 0024](decisions/0024-warn-about-calibration-by-group.md)). It flags three of the six judged groups, among them applicants under 26: 0.342 predicted, 0.432 observed. The paper asks for all important slices. Slices by purpose, amount or duration are not measured, and no error is compared with that of the previous model, so this is not the full point. A person reads the results in [RESULTS.md](../RESULTS.md#calibration-warnings-make-pipeline) |
| Model 7: The model is tested for considerations of inclusion | automated | 1 | Each run compares approval rates by group with a target of 0.80 and publishes a warning below it ([record 0021](decisions/0021-train-for-equal-opportunity-by-age.md)). There are two warnings at the moment. Sex cannot be tested with this data |

## ML infrastructure

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Infra 1: Training is reproducible | automated | 1 | `train` in [ci.yml](../.github/workflows/ci.yml) trains from scratch and fails if a number differs from RESULTS.md ([check_results.py](../scripts/check_results.py)). It compares the decimals shown there, and not the model files bit by bit |
| Infra 2: Model specs are unit tested | automated | 1 | [test_penalty.py](../tests/test_penalty.py), [test_select.py](../tests/test_select.py) and [test_config.py](../tests/test_config.py) |
| Infra 3: The ML pipeline is integration tested | automated | 1 | CI runs it on the real data, from the download to answers from a Kubernetes cluster |
| Infra 4: Model quality is validated before serving | automated | 1 | Gates on ranking, probabilities and cost, then a comparison with the champion ([test_train.py](../tests/test_train.py)). In CI the champion is the released model ([test_restore.py](../tests/test_restore.py)) |
| Infra 5: The model is debuggable | by hand | 0.5 | For one applicant, [explain.py](../src/credit_risk/explain.py) gives the effect of each answer on the log-odds, and [RESULTS.md](../RESULTS.md#reasons) works through an example. There is no tool that shows each step |
| Infra 6: Models are canaried before serving | not done | 0 | CI loads the exact model into the image and scores a made-up applicant, and the service does the same before it takes a new champion. Both find a model that does not fit the serving code. No model ever gets a small share of live traffic first |
| Infra 7: Serving models can be rolled back | not done | 0 | Partly covered. CI runs the command of the [README](../README.md#how-a-model-gets-released) against a running API, which then serves version 1 again (`test_the_roll_back_command_of_the_readme` in [test_serve.py](../tests/test_serve.py)). The Kubernetes deployment uses an image with the model inside, which that command does not change. Going back to an earlier image was never tried, and the paper asks operators to practise |

## Monitoring

| Test | Verdict | Points | Evidence |
|---|---|---|---|
| Monitor 1: Dependency changes result in notification | automated | 1 | [Dependabot](../.github/dependabot.yml) opens a pull request for a new version, and a changed data file stops the download (`test_a_file_with_the_wrong_hash_is_refused` in [test_data.py](../tests/test_data.py)) |
| Monitor 2: Data invariants hold for inputs | automated | 1 | Training and the API check every row against the same schema. The API refuses what breaks it with a 422 |
| Monitor 3: Training and serving are not skewed | by hand | 0.5 | The preprocessing is part of the model, so there is one code path. The inputs that a running API logged were compared with the training data once, by hand ([RESULTS.md](../RESULTS.md#drift)) |
| Monitor 4: Models are not too stale | not done | 0 | Nothing reports the age of the served model |
| Monitor 5: Models are numerically stable | not done | 0 | Partly covered. A fit with the penalty that does not converge stops the run. The API gives no decision on a nan or infinite score, counts it (`credit_risk_invalid_scores_total`) and does not take a model that gives one for a made-up applicant. The paper also asks for plausible bounds on the weights and for alerts during training, and there are none |
| Monitor 6: Computing performance has not regressed | by hand | 0.5 | Response times before and after a change are in [RESULTS.md](../RESULTS.md#reasons). `/metrics` has a histogram of them, but no alert uses it |
| Monitor 7: Prediction quality has not regressed | not applicable | | It needs repayment outcomes, which the project does not have |

## What would raise it

In this order: a review by a second person (Model 1), a tried roll back of the deployed image (Infra 7), and the age of the served model in `/metrics` (Monitor 4).
