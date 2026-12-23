# mlops-credit-risk

Trains a credit-risk model, refuses to release it unless it makes cheaper decisions than the model already in service, and then serves and monitors it.

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FMaryamHajishah%2Fmlops-credit-risk%2Fmain%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/MaryamHajishah/mlops-credit-risk)](LICENSE)

[Quick start](#quick-start) · [How a model gets released](#how-a-model-gets-released) · [Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [Standards](docs/standards.md) · [Changelog](CHANGELOG.md) · [Limitations](#limitations)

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
| Protected attributes stay out | dropping them costs 0.005 ROC AUC and closes the approval gap by sex (ratio 0.79 to 0.99); the age gap remains (0.66); the figures by sex are not valid, see [Limitations](#limitations) | `make audit`, [model card](MODEL_CARD.md) |
| Invalid input gets a 422 | unknown category, out of range, infinity, protected attribute | [test_serve.py](tests/test_serve.py) |
| A new champion is served without a restart | alias checked every 60 s, the old model keeps serving if the registry is down | [test_serve.py](tests/test_serve.py) |
| Drift is detected | 400 applicants from the same dataset: score PSI 0.03, exit 0. Larger and longer loans: PSI 2.31 and 0.55, exit 1 | [Monitoring](#monitoring) |
| The image runs on its own | model inside, non-root, read-only file system on Kubernetes | `make image smoke kind` |
| Every decision says why | up to 3 answers that raise the risk most, compared with a typical applicant | [test_explain.py](tests/test_explain.py), [Serving](#serving) |
| The published image can be traced | signed SLSA build provenance and SBOM, no fixable HIGH or CRITICAL vulnerability | [Supply chain](#supply-chain) |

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
ok    predict: {"request_id":"ec5bdcbf-...","default_probability":0.0516,"decision":"approve","threshold":0.1667,"model_version":"1","reasons":[...]}
ok    reasons: 3 given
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
{"request_id": "ec5bdcbf-...", "default_probability": 0.0516, "decision": "approve", "threshold": 0.1667, "model_version": "1",
 "reasons": [{"feature": "checking_status", "value": "<0", "typical": "no checking", "effect": 0.0397},
             {"feature": "installment_commitment", "value": 4.0, "typical": 3.0, "effect": 0.0127},
             {"feature": "existing_credits", "value": 2.0, "typical": 1.0, "effect": 0.0082}]}
```

**Reasons.** Each answer is replaced, one at a time, by the typical value from the training data (median, or most frequent category), and the applicant is scored again. `effect` is how much lower the default probability would be with the typical value. The three largest positive effects are returned, so a low-risk applicant can get fewer. This works for any model and needs one extra call to the model per request. The EU Consumer Credit Directive, in force since 20 November 2026, gives an applicant the right to a clear explanation when an automated assessment is involved; these reasons are what the person handling a `review` starts from. See the [model card](MODEL_CARD.md#regulation).

The threshold, the feature list, the drift reference and the typical applicant are stored inside the model, so serving cannot disagree with training. `/health` is the liveness probe, `/ready` the readiness probe, `/metrics` is for Prometheus. The API refuses pickled models, because loading a pickle can run code. It loads skops files, with an allow-list of types kept in this repository and not in the model file.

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
| `test` | ruff, zizmor on the workflows, 76 tests on synthetic data with a private MLflow backend, coverage of at least 85% | a broken rule or an untested one, an unpinned action |
| `train` | downloads the data, trains three candidates, exports the champion and scores the example stored with it, writes the decision table to the job summary | changed data, a model that fails its gates, a model that cannot score its own example |
| `image` | builds the image with the champion inside, scans it with Trivy, writes an SBOM, runs it, deploys it to a kind cluster, calls it from outside | a HIGH or CRITICAL vulnerability that an update would fix, an image that builds but cannot serve |
| publish | on `main`, pushes the image that passed these checks (it is not rebuilt) and signs its build provenance and SBOM | |

### Supply chain

Every action in the workflow is pinned to a full commit SHA, because a tag can be moved to other code: that is how `tj-actions/changed-files` (March 2025) and `aquasecurity/trivy-action` (March 2026) leaked secrets from thousands of pipelines. Checkouts do not keep the token, each job gets only the permissions it needs, and `make lint` runs [zizmor](https://docs.zizmor.sh) to keep it that way. Base images are pinned by digest. Dependabot proposes updates to the actions, `uv.lock` and the base image every week, but only for releases at least 7 days old.

When the image is built, its runtime stage installs Debian package updates (security fixes included), so a fix that Debian has already published does not wait for a new upstream `python` image. Two builds of the same commit can therefore differ, and the SBOM and the signed provenance record what shipped. [SECURITY.md](SECURITY.md) sets out the policy, and [decision record 0001](docs/decisions/0001-apply-debian-updates-at-image-build.md) gives the reasons.

The image on GitHub Container Registry carries a [SLSA](https://slsa.dev) build provenance attestation and a CycloneDX SBOM, both signed through Sigstore. Anyone can check that an image was built by this workflow from this repository:

```bash
gh attestation verify oci://ghcr.io/maryamhajishah/mlops-credit-risk:latest -R MaryamHajishah/mlops-credit-risk
```

## Design decisions

| Decision | Instead of | Why | Record |
|---|---|---|---|
| Threshold `1 / (1 + 5)` from the cost matrix | 0.50, or a threshold tuned on data | needs no fitting, and follows from the costs when probabilities are calibrated | [0002](docs/decisions/0002-take-the-threshold-from-the-cost-matrix.md) |
| Cost with a paired bootstrap decides promotion | a higher ROC AUC | on 200 rows, ROC AUC differences between these models are noise (+0.001, sd 0.019 over 50 splits) | [0003](docs/decisions/0003-promote-on-cost-with-a-paired-bootstrap.md) |
| Registry alias | registry stages | stages are deprecated in MLflow; an alias moves in one step and rolls back the same way | [0004](docs/decisions/0004-track-and-register-models-in-mlflow.md) |
| Model baked into the image | loading from the registry at start-up | one image tag is one model, and a registry outage cannot stop a deployment | [0005](docs/decisions/0005-bake-the-model-into-the-image.md) |
| Protected attributes excluded and audited | excluded only | removing a column does not remove its proxies, so the audit has to stay | [0006](docs/decisions/0006-exclude-and-audit-protected-attributes.md) |
| PSI in a few lines of NumPy | Evidently | one formula is enough here, and it adds nothing to the image | [0008](docs/decisions/0008-compute-drift-with-psi-in-numpy.md) |
| SQLite tracking store | a tracking server | one developer; `MLFLOW_TRACKING_URI` points at a server without code changes | [0004](docs/decisions/0004-track-and-register-models-in-mlflow.md) |
| Reasons by replacing one answer with the typical value | SHAP | works for any model, adds nothing to the image, one model call per request; it ignores interactions between answers | [0009](docs/decisions/0009-give-reasons-by-replacing-one-answer.md) |
| A made-up typical applicant as the MLflow input example | a row from the data | no real person's data is stored in the model or the image | [0010](docs/decisions/0010-use-a-synthetic-input-example.md) |
| Actions pinned to commit SHAs, updated after 7 days | version tags | a tag can be moved; a week gives time for a hijacked release to be found | [0011](docs/decisions/0011-pin-and-sign-the-supply-chain.md) |
| Telemetry off (`MLFLOW_DISABLE_TELEMETRY`) | MLflow's default | a credit service should make no outbound calls nobody asked for | no record |

## Limitations

- 1,000 rows from 1973 to 1975: enough to exercise the pipeline, too few and too old to lend with.
- Every candidate is judged on the same 200 rows, so after many candidates the champion is partly fitted to them.
- The registry in CI starts empty on every run. A comparison across releases needs a tracking server.
- No authentication or TLS on the API: it expects to sit behind a gateway.
- Drift is measured on inputs and scores. Without repayment outcomes, a change in their relation to default goes unseen.
- Retraining is started by a person.
- Reasons compare with a typical applicant. In this data the most common checking-account answer, "no checking", is also the lowest-risk one, so having a checking account is often a reason. That is what the data says, and a reviewer has to read it that way.
- The approval gap by sex reported here and in the model card is not valid: the dataset cannot tell the sexes apart ([record 0006](docs/decisions/0006-exclude-and-audit-protected-attributes.md)). It stays until the data is corrected.

## Layout

```text
params.yaml        every setting that changes a run
src/credit_risk/   schema, data, validate, config, train, evaluate, explain, registry, export, serve, monitor, audit
tests/             76 tests, no network
scripts/           smoke test and traffic generator
deploy/k8s.yaml    Deployment, Service, PodDisruptionBudget
docs/              standards and goals, decision records, chart
.github/           CI workflow, Dependabot and pull request template
.devcontainer/     development environment
AGENTS.md          rules for coding agents
CONTRIBUTING.md    set-up, workflow, releases and Definition of Done
CHANGELOG.md       notable changes by version
```

MIT licence. Data: German Credit (Statlog), from [OpenML](https://www.openml.org/d/31).
