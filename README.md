# mlops-credit-risk

Trains a credit-risk model, refuses to release it unless it makes cheaper decisions than the model already in service, and then serves and monitors it.

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FMaryamHajishah%2Fmlops-credit-risk%2Fmain%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/MaryamHajishah/mlops-credit-risk)](LICENSE)

[Quick start](#quick-start) · [How a model gets released](#how-a-model-gets-released) · [Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [Datasheet](docs/datasheet.md) · [Standards](docs/standards.md) · [Changelog](CHANGELOG.md) · [Limitations](#limitations)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.svg">
    <img alt="Cost per applicant by decision threshold. The usual 0.50 cut-off costs more than sending every applicant to review; the threshold taken from the cost matrix costs less." src="docs/img/cost-light.svg" width="760">
  </picture>
  <br><sub>Logistic regression, out-of-fold predictions on all 1,000 applicants of South German Credit. The table below uses the 200 held-out rows.</sub>
</p>

A classifier with a ROC AUC of 0.75 can still make bad decisions. The South German Credit dataset comes with a cost matrix: approving an applicant who defaults costs 5, sending a good one to review costs 1. Under those costs, the usual 0.50 cut-off is more expensive than reviewing every applicant by hand in all 50 of 50 random splits. The pipeline therefore derives the threshold from the costs and treats cost as the metric that decides a release.

## What it does

| Claim | Measured | Where to check |
|---|---|---|
| The decision threshold comes from the costs | 0.570 per applicant at 1/6, 0.855 at 0.50, 0.700 with no model | `make audit` |
| A model without skill is never registered | baseline rejected by three gates (ROC AUC, Brier skill, cost) | `make pipeline` |
| A challenger needs evidence | gradient boosting refused: bootstrap confidence 0.14, 0.90 needed | `make pipeline` |
| A registry outage cannot promote a model | the run fails and the champion stays | [test_train.py](tests/test_train.py) |
| Protected attributes stay out | dropping them costs 0.006 cross-validated ROC AUC, inside the noise; the approval gap by age remains (ratio 0.66) | `make audit`, [model card](MODEL_CARD.md) |
| Invalid input gets a 422 | unknown category, out of range, infinity, protected attribute | [test_serve.py](tests/test_serve.py) |
| A new champion is served without a restart | alias checked every 60 s, the old model keeps serving if the registry is down | [test_serve.py](tests/test_serve.py) |
| Drift is detected | 400 applicants from the same dataset: score PSI 0.01, exit 0. Larger and longer loans: PSI 0.58 and 2.37, exit 1 | [Monitoring](#monitoring) |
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
  roc_auc 0.746  brier_skill 0.150  cost 0.570 (no model: 0.700)
gradient_boosting: registered. does not beat champion v1: saves -0.085 per applicant, confidence 0.14 (needs 0.90)
```

Then `make ui` shows the runs at http://localhost:5000, and `make serve` starts the API with a filled-in example at http://localhost:8000/docs.

```bash
make image smoke
```

```text
ok    ready: {"status":"ready","model_version":"1"}
ok    predict: {"request_id":"6ea01fb5-...","default_probability":0.0697,"decision":"approve","threshold":0.1667,"model_version":"1","reasons":[...]}
ok    reasons: 3 given
ok    unknown category refused: HTTP 422
ok    out of range refused: HTTP 422
ok    protected attribute refused: HTTP 422
ok    metrics: HTTP 200
```

## How a model gets released

```mermaid
flowchart LR
    A[UCI data] --> B{data contract<br/>and checksum}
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

**Data contract.** [schema.py](src/credit_risk/schema.py) lists every column with its codes, labels and accepted values. The download, the pandera checks, the API request model and the test data are all built from it. The downloaded file and the parsed data must each match a pinned SHA-256. The [datasheet](docs/datasheet.md) has the codebook and what is known about the data.

**Gates.** ROC AUC of at least 0.70, probabilities at least 10% better than the base rate (Brier skill), and a lower cost than both approving everyone and reviewing everyone. Failed runs stay visible in MLflow.

**Promotion.** The champion is loaded and scored again on the same held-out rows as the challenger. A paired bootstrap over those rows gives the probability that the challenger costs less. The alias moves at 0.90 or more. A tie is not an improvement, so retraining the same model changes nothing.

**Roll back.** Versions are kept, so going back is one command:

```bash
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('credit-risk-sgc', 'champion', '1')"
```

## Serving

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{"duration": 12, "amount": 1500, "status": "< 0 DM", "credit_history": "all credits at this bank paid back duly", "purpose": "furniture/equipment", "savings": "100 <= x < 500 DM", "employment_duration": ">= 7 yrs", "installment_rate": "25 <= x < 35", "other_debtors": "none", "present_residence": ">= 7 yrs", "property": "car or other", "other_installment_plans": "none", "housing": "rent", "number_credits": "2-3", "job": "skilled employee/official", "people_liable": "0 to 2", "telephone": "yes (under customer name)"}'
```

```json
{"request_id": "6ea01fb5-...", "default_probability": 0.0697, "decision": "approve", "threshold": 0.1667, "model_version": "1",
 "reasons": [{"feature": "status", "value": "< 0 DM", "typical": ">= 200 DM or salary for at least 1 year", "effect": 0.0516},
             {"feature": "number_credits", "value": "2-3", "typical": "1", "effect": 0.0263},
             {"feature": "property", "value": "car or other", "typical": "building soc. savings agr./life insurance", "effect": 0.0174}]}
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
     duration 2.368    act
       amount 0.580    act
        score 0.141  watch
      purpose 0.020 stable
          ...
drift: duration, amount. Check the source data, then retrain.
```

## CI

| Job | What it does | What it blocks |
|---|---|---|
| `test` | ruff, zizmor on the workflows, 87 tests on synthetic data with a private MLflow backend, coverage of at least 85% | a broken rule or an untested one, an unpinned action |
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
| Cost with a paired bootstrap decides promotion | a higher ROC AUC | the two do not agree: gradient boosting has the higher ROC AUC in 39 of 50 splits, and on the held-out rows its decisions cost 0.085 more per applicant | [0003](docs/decisions/0003-promote-on-cost-with-a-paired-bootstrap.md) |
| Registry alias | registry stages | stages are deprecated in MLflow; an alias moves in one step and rolls back the same way | [0004](docs/decisions/0004-track-and-register-models-in-mlflow.md) |
| Model baked into the image | loading from the registry at start-up | one image tag is one model, and a registry outage cannot stop a deployment | [0005](docs/decisions/0005-bake-the-model-into-the-image.md) |
| Protected attributes excluded and audited | excluded only | removing a column does not remove its proxies, so the audit has to stay. It covers only groups the data records | [0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md) |
| PSI in a few lines of NumPy | Evidently | one formula is enough here, and it adds nothing to the image | [0008](docs/decisions/0008-compute-drift-with-psi-in-numpy.md) |
| SQLite tracking store | a tracking server | one developer; `MLFLOW_TRACKING_URI` points at a server without code changes | [0004](docs/decisions/0004-track-and-register-models-in-mlflow.md) |
| Reasons by replacing one answer with the typical value | SHAP | works for any model, adds nothing to the image, one model call per request; it ignores interactions between answers | [0009](docs/decisions/0009-give-reasons-by-replacing-one-answer.md) |
| A made-up typical applicant as the MLflow input example | a row from the data | no real person's data is stored in the model or the image | [0010](docs/decisions/0010-use-a-synthetic-input-example.md) |
| Actions pinned to commit SHAs, updated after 7 days | version tags | a tag can be moved; a week gives time for a hijacked release to be found | [0011](docs/decisions/0011-pin-and-sign-the-supply-chain.md) |
| South German Credit | the Statlog copy of German Credit | the Statlog labels are wrong for many columns, so a reason built on them can be false | [0017](docs/decisions/0017-use-the-south-german-credit-release.md) |
| Telemetry off (`MLFLOW_DISABLE_TELEMETRY`) | MLflow's default | a credit service should make no outbound calls nobody asked for | no record |

## Limitations

- 1,000 rows from 1973 to 1975: enough to exercise the pipeline, too few and too old to lend with.
- Bad credits are heavily oversampled. The 30% base rate and the predicted probabilities do not describe real applicants, and the 1/6 threshold is right only for a population like this sample. See the [datasheet](docs/datasheet.md).
- Every candidate is judged on the same 200 rows, so after many candidates the champion is partly fitted to them.
- The registry in CI starts empty on every run. A comparison across releases needs a tracking server.
- No authentication or TLS on the API: it expects to sit behind a gateway.
- Drift is measured on inputs and scores. Without repayment outcomes, a change in their relation to default goes unseen.
- Retraining is started by a person.
- Reasons compare with a typical applicant. The most common checking-account answer is ">= 200 DM or salary for at least 1 year", which also has the lowest bad rate (12%, against 49% with no account). So any other account status can be a reason. The champion gives it as a reason for 606 of the 1,000 applicants.
- Some patterns in the data are not what a reader expects. Applicants with real estate have the highest bad rate of the property groups (44%). A reason says what the model learned from this sample and does not say what causes default.
- The data cannot tell the sexes apart, so nothing here shows whether decisions differ by sex ([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).

## Layout

```text
params.yaml        every setting that changes a run
src/credit_risk/   schema, data, validate, config, train, evaluate, explain, registry, export, serve, monitor, audit
tests/             87 tests, no network
scripts/           smoke test and traffic generator
deploy/k8s.yaml    Deployment, Service, PodDisruptionBudget
docs/              standards and goals, datasheet, decision records, chart
.github/           CI workflow, Dependabot and pull request template
.devcontainer/     development environment
AGENTS.md          rules for coding agents
CONTRIBUTING.md    set-up, workflow, releases and Definition of Done
CHANGELOG.md       notable changes by version
```

MIT licence for the code. Data: South German Credit, [UCI dataset 522](https://archive.ics.uci.edu/dataset/522/south+german+credit), DOI [10.24432/C5X89F](https://doi.org/10.24432/C5X89F), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset is downloaded and not redistributed here.
