# mlops-credit-risk

Trains a credit-risk model, refuses to release it unless it makes cheaper decisions than the model already in service, and then serves and monitors it.

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FMaryamHajishah%2Fmlops-credit-risk%2Fmain%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/MaryamHajishah/mlops-credit-risk)](LICENSE)

[Quick start](#quick-start) · [How a model gets released](#how-a-model-gets-released) · [Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [Limitations](#limitations)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.svg">
    <img alt="Cost per applicant by decision threshold. The usual 0.50 cut-off costs more than sending every applicant to review; the threshold taken from the cost matrix costs less." src="docs/img/cost-light.svg" width="760">
  </picture>
  <br><sub>Logistic regression, out-of-fold predictions on all 1,000 applicants. The table below uses the 200 held-out rows.</sub>
</p>

A classifier with a ROC AUC of 0.80 can still make bad decisions. The German Credit dataset comes with a cost matrix: approving an applicant who defaults costs 5, sending a good one to review costs 1. Under those costs, the usual 0.50 cut-off is more expensive than reviewing every applicant by hand in 49 of 50 random splits. The pipeline therefore derives the threshold from the costs and treats cost as the metric that decides a release.

## What it does

| Claim | Measured | Where to check |
|---|---|---|
| The decision threshold comes from the costs | 0.575 per applicant at 1/6, 0.755 at 0.50, 0.700 with no model | `make audit` |
| A model without skill is never registered | baseline rejected by three gates (ROC AUC, Brier skill, cost) | `make pipeline` |
| A challenger needs evidence | gradient boosting refused: bootstrap confidence 0.37, 0.90 needed | `make pipeline` |
| A registry outage cannot promote a model | the run fails and the champion stays | [test_train.py](tests/test_train.py) |
| Protected attributes stay out | dropping them costs 0.005 ROC AUC and closes the approval gap by sex (ratio 0.79 to 0.99); the age gap remains (0.66) | `make audit`, [model card](MODEL_CARD.md) |
| Invalid input gets a 422 | unknown category, out of range, infinity, protected attribute | [test_serve.py](tests/test_serve.py) |
| A new champion is served without a restart | alias checked every 60 s, the old model keeps serving if the registry is down | [test_serve.py](tests/test_serve.py) |
| Drift is detected | 400 applicants from the same dataset: score PSI 0.03, exit 0. Larger and longer loans: PSI 2.31 and 0.55, exit 1 | [Monitoring](#monitoring) |
| The image runs on its own | model inside, non-root, read-only file system on Kubernetes | `make image smoke kind` |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and, for the image, Docker.

```bash
git clone https://github.com/MaryamHajishah/mlops-credit-risk && cd mlops-credit-risk
make install data pipeline
```

```text
baseline: rejected. gate failed: roc_auc 0.500 is below 0.7; brier_skill 0.000 is below 0.1; cost 0.700 does not beat the no-model policy 0.700
logistic_regression: promoted. first model to pass the gates
  roc_auc 0.799  brier_skill 0.254  cost 0.575 (no model: 0.700)
gradient_boosting: registered. does not beat champion v1: saves -0.020 per applicant, confidence 0.37 (needs 0.90)
```

Then `make ui` shows the runs at http://localhost:5000, and `make serve` starts the API with a filled-in example at http://localhost:8000/docs.

```bash
make image smoke
```

```text
ok    ready: {"status":"ready","model_version":"1"}
ok    predict: {"request_id":"ec5bdcbf-...","default_probability":0.0516,"decision":"approve","threshold":0.1667,"model_version":"1"}
ok    unknown category refused: HTTP 422
ok    out of range refused: HTTP 422
ok    protected attribute refused: HTTP 422
ok    metrics: HTTP 200
```

## How a model gets released

```mermaid
flowchart LR
    A[OpenML data] --> B{data contract<br/>and checksum}
    B -->|pass| C[train and evaluate<br/>MLflow run]
    C --> D{gates}
    D -->|pass| E[register version]
    E --> F{cheaper than<br/>the champion?}
    F -->|yes| G[move champion alias]
    G --> H[image] --> I[smoke test] --> J[Kubernetes]
    B -->|fail| X[stop]
    D -->|fail| Y[logged, not registered]
    F -->|not proven| Z[registered, not served]
```

**Data contract.** [schema.py](src/credit_risk/schema.py) lists every column with its accepted values. The pandera checks, the API request model and the test data are all built from it. The parsed data must also match a pinned SHA-256.

**Gates.** ROC AUC of at least 0.70, probabilities at least 10% better than the base rate (Brier skill), and a lower cost than both approving everyone and reviewing everyone. Failed runs stay visible in MLflow.

**Promotion.** The champion is loaded and scored again on the same held-out rows as the challenger. A paired bootstrap over those rows gives the probability that the challenger costs less. The alias moves at 0.90 or more. A tie is not an improvement, so retraining the same model changes nothing.

**Roll back.** Versions are kept, so going back is one command:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('credit-risk', 'champion', '1')"
```

## Serving

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{"duration": 6, "credit_amount": 1169, "installment_commitment": 4, "residence_since": 4, "existing_credits": 2, "num_dependents": 1, "checking_status": "<0", "credit_history": "critical/other existing credit", "purpose": "radio/tv", "savings_status": "no known savings", "employment": ">=7", "other_parties": "none", "property_magnitude": "real estate", "other_payment_plans": "none", "housing": "own", "job": "skilled", "own_telephone": "yes"}'
```

```json
{"request_id": "ec5bdcbf-...", "default_probability": 0.0516, "decision": "approve", "threshold": 0.1667, "model_version": "1"}
```

The threshold, the feature list and the drift reference are stored inside the model, so serving cannot disagree with training. `/health` is the liveness probe, `/ready` the readiness probe, `/metrics` is for Prometheus. The API refuses pickled models, because loading a pickle can run code. It loads skops files, with an allow-list of types kept in this repository and not in the model file.

## Monitoring

`/metrics` exposes decisions by model version, latency, the score distribution, failed registry checks and a live Population Stability Index (PSI) of the last 1,000 scores. With `PREDICTION_LOG` set, each decision is also written as a JSON line, and the drift report compares every input with the training data:

```bash
PREDICTION_LOG=predictions.jsonl make serve                                  # terminal 1
uv run python scripts/traffic.py http://localhost:8000 --shift               # terminal 2: larger, longer loans
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -m credit_risk.monitor predictions.jsonl   # exits 1 on drift
```

```text
       column   psi status
     duration 2.313    act
credit_amount 0.550    act
        score 0.235  watch
   employment 0.013 stable
          ...
drift: duration, credit_amount. Check the source data, then retrain.
```

## CI

| Job | What it does | What it blocks |
|---|---|---|
| `test` | ruff, 67 tests on synthetic data with a private MLflow backend, coverage of at least 85% | a broken rule or an untested one |
| `train` | downloads the data, trains three candidates, writes the decision table to the job summary | changed data, a model that fails its gates |
| `image` | builds the image with the champion inside, runs it, deploys it to a kind cluster, calls it from outside | an image that builds but cannot serve |
| publish | on `main`, pushes the image to GitHub Container Registry by commit SHA | |

## Design decisions

| Decision | Instead of | Why |
|---|---|---|
| Threshold `1 / (1 + 5)` from the cost matrix | 0.50, or a threshold tuned on data | needs no fitting, and follows from the costs when probabilities are calibrated |
| Cost with a paired bootstrap decides promotion | a higher ROC AUC | on 200 rows, ROC AUC differences between these models are noise (+0.001, sd 0.019 over 50 splits) |
| Registry alias | registry stages | stages are deprecated in MLflow; an alias moves in one step and rolls back the same way |
| Model baked into the image | loading from the registry at start-up | one image tag is one model, and a registry outage cannot stop a deployment |
| Protected attributes excluded and audited | excluded only | removing a column does not remove its proxies, so the audit has to stay |
| PSI in a few lines of NumPy | Evidently | one formula is enough here, and it adds nothing to the image |
| SQLite tracking store | a tracking server | one developer; `MLFLOW_TRACKING_URI` points at a server without code changes |

## Limitations

- 1,000 rows from the 1990s: enough to exercise the pipeline, too few and too old to lend with.
- Every candidate is judged on the same 200 rows, so after many candidates the champion is partly fitted to them.
- The registry in CI starts empty on every run. A comparison across releases needs a tracking server.
- No authentication or TLS on the API: it expects to sit behind a gateway.
- Drift is measured on inputs and scores. Without repayment outcomes, a change in their relation to default goes unseen.
- Retraining is started by a person.

## Layout

```text
params.yaml        every setting that changes a run
src/credit_risk/   schema, data, validate, config, train, evaluate, registry, export, serve, monitor, audit
tests/             67 tests, no network
scripts/           smoke test and traffic generator
deploy/k8s.yaml    Deployment, Service, PodDisruptionBudget
```

MIT licence. Data: German Credit (Statlog), from [OpenML](https://www.openml.org/d/31).
