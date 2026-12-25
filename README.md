# Releasing a model safely

`mlops-credit-risk`

A pipeline that decides whether a new machine learning model may replace the one in use, and shows why. Credit risk is the example: the model estimates who will not repay a loan.

A new model can look better by luck, treat a group of people worse, or break in use. Here it is released only if it passes fixed checks and its decisions are shown to be cheaper than those of the model in use. Otherwise the old model stays. Some problems only give a warning, and the table says which.

You can [see it refuse a model](#see-it-refuse-a-model), or [try the service](#try-the-service) with one command.

This is not a system for real lending. It is a demonstration on 1,000 German loans from 1973 to 1975, and the service has no access control.

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/MaryamHajishah/mlops-credit-risk)](LICENSE)

## What can go wrong when a model is released

| What goes wrong | What stops it here | Proof |
|---|---|---|
| The new model is not really better | It must be cheaper with a confidence of 0.90. A copy of the model in use gets 0.00 | `test_a_copy_of_the_champion_is_registered_but_not_promoted` in [test_train.py](tests/test_train.py) |
| It is worse than having no model | It must cost less than approving everyone and than reviewing everyone | `test_baseline_is_blocked_by_the_gates` in [test_train.py](tests/test_train.py) |
| The data changed | Training stops if the data does not match its stored fingerprint (SHA-256) | `test_training_stops_when_the_dataset_changed` in [test_data.py](tests/test_data.py) |
| The model file was tampered with | CI checks the signature of the released image before it uses the model inside. The service refuses file types that can run code | [test_restore.py](tests/test_restore.py), [test_registry.py](tests/test_registry.py) |
| The published image is not the one that was tested | The tested image is pushed without a new build, then signed | steps from "Publish" on in [ci.yml](.github/workflows/ci.yml) |
| The model gives a broken score | The service answers with an error and no decision | `test_a_score_that_is_not_finite_gives_no_decision` in [test_serve.py](tests/test_serve.py) |
| The new model has to be taken back | One command, if the service reads from the model registry. Going back to an older image was never tried | `test_the_roll_back_command_of_the_readme` in [test_serve.py](tests/test_serve.py) |
| A group is treated worse | **Warns.** Training looks for a fairer model of equal cost and reports the gap that remains | `test_an_approval_gap_is_a_warning_and_never_blocks` in [test_train.py](tests/test_train.py) |
| The world has changed since training | **Warns.** A report, started by hand, compares new applicants with the training data. It cannot see whether people still repay as before | `test_command_fails_on_drift` in [test_monitor.py](tests/test_monitor.py) |

Confidence is the share of random redraws of the scored applicants in which the new model is cheaper (a bootstrap).

## See it refuse a model

You need [uv](https://docs.astral.sh/uv/). This trains and releases a first model on your computer:

```bash
git clone https://github.com/MaryamHajishah/mlops-credit-risk && cd mlops-credit-risk
make install data pipeline
```

Now try a model without skill, which gives everyone the same risk:

```bash
uv run python -W ignore -m credit_risk.train --model baseline
```

```text
baseline: rejected. gate failed: roc_auc 0.500 is below 0.7; brier_skill 0.000 is below 0.1; cost 0.700 does not beat the no-model policy 0.700; confidence 0.00 of saving over the no-model policy on the training rows is below 0.90
  roc_auc 0.500  brier_skill 0.000  cost 0.700 (no model: 0.700)
...
```

`roc_auc` says how well a model ranks applicants (0.5 is chance), `brier_skill` how much better its probabilities are than the average.

Then train the first model a second time with `make pipeline`. It passes the checks and is still refused, because it is not better:

```text
...
logistic_regression: registered. does not beat champion v1: saves +0.000 per applicant, confidence 0.00 (needs 0.90)
  roc_auc 0.736  brier_skill 0.148  cost 0.670 (no model: 0.700)
...
```

The champion is the model in use.

## Try the service

With Docker, this runs the released image:

```bash
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/maryamhajishah/mlops-credit-risk:latest
```

Open http://localhost:8000/docs, choose `/predict`, then "Try it out" and "Execute". A made-up applicant is filled in. The answer has a probability, a decision (`approve` or `review`) and up to three reasons. Ctrl+C stops it.

Only your own computer can reach it this way. Do not expose it: it has no login, rate limit or encryption ([API security](docs/api-security.md)). The image is built for x86-64, and was not tried on other processors.

## How a model gets released

```mermaid
flowchart LR
    A[data] --> B{matches its<br/>fingerprint?}
    B -->|yes| C[choose a model<br/>on the training rows]
    C --> D{passes the<br/>fixed checks?}
    D -->|yes| E{cheaper than the<br/>model in use?}
    E -->|yes| F[new model]
    E -->|not shown| G[old model stays]
    F --> H[build, scan and<br/>test the image]
    G --> H
    H --> I[publish and sign]
    B -->|no| X[stop]
    D -->|no| G
```

This runs in CI (automatic checks on GitHub) for each change. Only `main` publishes. A person starts retraining and merges.

To take a model back in a registry, point the champion at an earlier version:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('credit-risk-sgc', 'champion', '1')"
```

An image has its model inside and ignores this command.

## The example

The model approves a loan or sends it to a person. It never refuses anyone. Approving someone who does not repay costs 5, reviewing a good applicant costs 1.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.svg">
  <img alt="Cost per applicant by decision limit. The usual limit of 0.50 costs more than reviewing everyone, the limit taken from the costs less." src="docs/img/cost-light.svg" width="640">
</picture>

The chart uses all 1,000 applicants. The figures below are for the 200 test applicants, so they differ.

- On 200 test applicants the model costs 0.670 each, and reviewing everyone 0.700. Those rows alone are weak evidence (confidence 0.62). On the 800 training applicants, scored by models that had not seen them, it is above 0.99.
- The usual limit of 50% risk costs 0.900. So the limit comes from the costs: 1/6.
- Good applicants under 26 are approved at 0.81 of the rate of the others. The 95% interval is 0.61 to 1.01, so the target of 0.80 is not shown to be met. Among all applicants the ratio is 0.75, and the risk of the young is underestimated.

**When the model is not worth using.** The costs count a review of a bad applicant as free, by a reviewer who never errs. If a review costs only staff time, the model beats reviewing everyone only when that time costs more than 0.54, or 11% of the loss from one bad loan. With 5% bad loans, a realistic share, it would be worse than approving everyone: 0.50 against 0.25 ([both tables](RESULTS.md#when-the-model-is-worth-using-make-audit)).

## What this is not

- Not fit for lending: the data is small, about 50 years old and has far more bad loans than real life.
- Not proven for the model in use today. It was released before CI made this comparison, and a version without the fairness penalty was cheaper on the test applicants (0.570).
- Not finished: no second person reviews the code, and no real outcomes come back. The project gives itself 2.5 points in the [ML Test Score](docs/ml-test-score.md), a published checklist.
- Not proof of fairness. The [model card](MODEL_CARD.md#limitations) lists all limits.

## Five decisions that matter most

1. [A new model must be shown to be cheaper](docs/decisions/0003-promote-on-cost-with-a-paired-bootstrap.md)
2. [It is compared with the model that is really released](docs/decisions/0026-restore-the-champion-from-the-released-image.md)
3. [It must be shown to beat no model](docs/decisions/0028-require-evidence-that-the-model-beats-no-model.md)
4. [The test applicants never choose the model](docs/decisions/0019-choose-the-candidate-by-cross-validation.md)
5. [Fairness by age is trained for, and the gap is published](docs/decisions/0021-train-for-equal-opportunity-by-age.md)

[All records](docs/decisions/README.md)

## More

[Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [Data](docs/datasheet.md) · [Goals and their status](docs/standards.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Code: MIT. Data: [South German Credit](https://doi.org/10.24432/C5X89F), CC BY 4.0, downloaded and not included here.
