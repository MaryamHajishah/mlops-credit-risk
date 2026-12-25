# mlops-credit-risk

Trains a credit-risk model, looks for a fairer version of equal cost, refuses to release it unless it makes cheaper decisions than the model already in service, and then serves and monitors it.

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FMaryamHajishah%2Fmlops-credit-risk%2Fmain%2Fpyproject.toml)](pyproject.toml)
[![License](https://img.shields.io/github/license/MaryamHajishah/mlops-credit-risk)](LICENSE)

[Quick start](#quick-start) · [How a model gets released](#how-a-model-gets-released) · [Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [Datasheet](docs/datasheet.md) · [Standards](docs/standards.md) · [ML Test Score](docs/ml-test-score.md) · [API security](docs/api-security.md) · [Changelog](CHANGELOG.md) · [Limitations](#limitations)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.svg">
    <img alt="Cost per applicant by decision threshold. The usual 0.50 cut-off costs more than sending every applicant to review; the threshold taken from the cost matrix costs less." src="docs/img/cost-light.svg" width="760">
  </picture>
  <br><sub>The released logistic regression, out-of-fold predictions on all 1,000 applicants of South German Credit. The table below uses the 200 held-out rows.</sub>
</p>

A classifier with a ROC AUC of 0.75 can still make bad decisions. The South German Credit dataset comes with a cost matrix: approving an applicant who defaults costs 5, sending a good one to review costs 1. Under those costs, the usual 0.50 cut-off is more expensive than reviewing every applicant by hand in all 50 of 50 random splits. The pipeline therefore derives the threshold from the costs and treats cost as the metric that decides a release.

## What it does

| Claim | Measured | Where to check |
|---|---|---|
| The decision threshold comes from the costs | 0.670 per applicant at 1/6, 0.900 at 0.50, 0.700 with no model. Over 50 random splits: 0.588, 0.941 and 0.700 | `make audit` |
| The model is chosen without the held-out rows | cross-validated cost 0.558 for logistic regression and 0.548 for gradient boosting. The difference of 0.010 is inside one standard error (0.022), so the simpler one is chosen | `make pipeline`, [test_select.py](tests/test_select.py) |
| A model without skill is never registered | baseline rejected by three gates (ROC AUC, Brier skill, cost) | `uv run python -m credit_risk.train --model baseline` |
| A challenger needs evidence | the champion's configuration trained again: bootstrap confidence 0.00, 0.90 needed | `make pipeline` a second time |
| Training looks for a fairer model of equal cost | good applicants under 26 are approved at 0.81 of the rate of the others, up from 0.72, at the same cross-validated cost. The ratio among all applicants is 0.75, which is a warning | `make pipeline`, [record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md) |
| A registry outage cannot promote a model | the run fails and the champion stays | [test_train.py](tests/test_train.py) |
| Protected attributes stay out | dropping them costs 0.006 cross-validated ROC AUC, inside the noise. Age is used in training only, to narrow the gap | `make audit`, [model card](MODEL_CARD.md) |
| Invalid input is refused | 422 for an unknown category, a number out of range, infinity or a protected attribute, 413 for a body over 16 KiB | [test_serve.py](tests/test_serve.py) |
| A new champion is served without a restart | alias checked every 60 s, the old model keeps serving if the registry is down | [test_serve.py](tests/test_serve.py) |
| Drift is detected | 400 applicants from the same dataset: score PSI 0.02, exit 0. Larger and longer loans: PSI 0.58 and 2.37, exit 1 | [Monitoring](#monitoring) |
| The image runs on its own | model inside, non-root, read-only file system, in a namespace that enforces the Restricted profile | `make image smoke kind` |
| Every decision says why | up to 3 answers that raise the risk most above that of the average applicant | [test_explain.py](tests/test_explain.py), [Serving](#serving) |
| The published image can be traced | signed SLSA build provenance and SBOM, no fixable HIGH or CRITICAL vulnerability | [Supply chain](#supply-chain) |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and, for the image, Docker.

```bash
git clone https://github.com/MaryamHajishah/mlops-credit-risk && cd mlops-credit-risk
make install data pipeline
```

```text
Cost per applicant, cross-validated on the 800 training rows
          candidate  cost  difference  standard_error chosen
           baseline 0.700       0.152           0.038
logistic_regression 0.558       0.010           0.022    yes
  gradient_boosting 0.548       0.000           0.000

Penalty on the gap by age, on the same folds
penalty  cost  difference  standard_error  roc_auc  ratio  ratio_if_good chosen
      0 0.558       0.003           0.010    0.778  0.617          0.718
   0.03 0.555       0.001           0.007    0.776  0.656          0.750
    0.1 0.555       0.000           0.000    0.772  0.712          0.790
    0.3 0.557       0.002           0.005    0.767  0.750          0.807    yes
      1 0.568       0.013           0.008    0.764  0.773          0.818
logistic_regression: promoted. first model to pass the gates
  roc_auc 0.736  brier_skill 0.148  cost 0.670 (no model: 0.700)
  warning: age under 26: approval ratio among applicants 0.750 is below the target 0.80
  warning: personal_status female: single: approval ratio among good applicants 0.794 is below the target 0.80
```

Then `make ui` shows the runs at http://localhost:5000, and `make serve` starts the API with a filled-in example at http://localhost:8000/docs.

```bash
make image smoke
```

```text
ok    ready: {"status":"ready","model_version":"1"}
ok    predict: {"request_id":"6ea01fb5-...","default_probability":0.0818,"decision":"approve","threshold":0.1667,"model_version":"1","reasons":[...]}
ok    reasons: 3 given
ok    unknown category refused: HTTP 422
ok    out of range refused: HTTP 422
ok    protected attribute refused: HTTP 422
ok    oversized body refused: HTTP 413
ok    metrics: HTTP 200
```

## How a model gets released

```mermaid
flowchart LR
    A[UCI data] --> B{data contract<br/>and checksum}
    B -->|pass| S[choose a candidate<br/>cross-validation on<br/>the training rows]
    S --> P[choose a penalty<br/>that narrows the gap by age<br/>on the same folds]
    P --> C[train the chosen model<br/>MLflow run]
    C --> W[warn about<br/>remaining gaps]
    W --> D{gates}
    D -->|pass| E[register version]
    E --> F{cheaper than<br/>the champion?}
    F -->|yes| G[move champion alias]
    G --> H[image] --> I[smoke test] --> J[Kubernetes]
    B -->|fail| X[stop]
    D -->|fail| Y[logged, not registered]
    F -->|not proven| Z[registered, not served]
```

**Data contract.** [schema.py](src/credit_risk/schema.py) lists every column with its codes, labels and accepted values. The download, the pandera checks, the API request model and the test data are all built from it. The downloaded file and the parsed data must each match a pinned SHA-256. The [datasheet](docs/datasheet.md) has the codebook and what is known about the data.

**Model choice.** Three candidates are compared by 5-fold cross-validation repeated 10 times, on the 800 training rows only. The simplest one whose cost is within one standard error of the lowest is chosen, and only that one is trained and released. The choice is written to `dist/selection.json`, and training stops if that file is missing or was made with other data or settings. The 200 held-out rows are used once per release, for the gates and against the champion ([record 0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md)).

**Gates.** ROC AUC of at least 0.70, probabilities at least 10% better than the base rate (Brier skill), and a lower cost than both approving everyone and reviewing everyone. Failed runs stay visible in MLflow.

**Fairness.** Plain logistic regression approves good applicants under 26 less often than other good applicants. So its training looks for a fairer version: a penalty on that gap is tried at five strengths, on the same training folds. Among the versions within one standard error of the cheapest, the smallest penalty that brings the ratio to 0.80 is used. Age enters this step of the training only. It is not an input of the model, and the API refuses it.

The price is calibration: the released model predicts a mean risk of 0.34 for applicants under 26, and 0.43 of them had a bad outcome. Any ratio that stays below 0.80 is published as a warning in the run, its MLflow tags and the job summary. It does not block the release. Groups under 50 are shown, never judged ([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)).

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
{"request_id": "6ea01fb5-...", "default_probability": 0.0818, "decision": "approve", "threshold": 0.1667, "model_version": "1",
 "reasons": [{"feature": "status", "value": "< 0 DM", "effect": 0.0262},
             {"feature": "number_credits", "value": "2-3", "effect": 0.0242},
             {"feature": "property", "value": "car or other", "effect": 0.0105}]}
```

**Reasons.** Each answer is replaced, one at a time, by every value it takes in the training data, and the log-odds of default are averaged with the training shares as weights. The answer's effect is the applicant's log-odds minus that average. `effect` gives it as a difference in default probability. The three largest positive effects are returned, so an answer that is average or better is never a reason, and a low-risk applicant can get fewer than three. For the served logistic regression the log-odds effect equals the SHAP value for independent features. The method works for any model and needs one extra call to the model per request ([record 0020](docs/decisions/0020-give-reasons-against-the-average-applicant.md)). The EU Consumer Credit Directive, in force since 20 November 2026, gives an applicant the right to a clear explanation when an automated assessment is involved; these reasons are what the person handling a `review` starts from. See the [model card](MODEL_CARD.md#regulation).

The threshold, the feature list, the drift reference and the distribution of each answer are stored inside the model, so serving cannot disagree with training. `/health` is the liveness probe, `/ready` the readiness probe, `/metrics` is for Prometheus. The API refuses pickled models, because loading a pickle can run code. It loads skops files, with an allow-list of types kept in this repository and not in the model file. The promotion step loads the champion the same way.

The API has no authentication, no rate limit and no TLS, so it must not be exposed without a gateway that adds them. The [assessment against the OWASP API Security Top 10](docs/api-security.md) says what is covered and what is not, and [record 0023](docs/decisions/0023-leave-access-control-to-a-gateway.md) gives the reasons.

## Monitoring

`/metrics` exposes decisions by model version, latency, the score distribution, failed registry checks and a live Population Stability Index (PSI) of the last 1,000 scores. With `PREDICTION_LOG` set, each decision is also written as a JSON line, and the drift report compares every input with the training data. It stops if the latest lines come from another training run than the model it is given. The file holds what applicants answered, so a new one can be read only by its owner, and nothing deletes old lines:

```bash
PREDICTION_LOG=predictions.jsonl make serve                                  # terminal 1
uv run python scripts/traffic.py http://localhost:8000 --shift               # terminal 2: larger, longer loans
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -m credit_risk.monitor predictions.jsonl   # exits 1 on drift
```

```text
       column   psi status
     duration 2.368    act
       amount 0.580    act
        score 0.146  watch
      purpose 0.020 stable
          ...
drift: duration, amount. Check the source data, then retrain.
```

## CI

| Job | What it does | What it blocks |
|---|---|---|
| `test` | ruff, zizmor on the workflows, 168 tests on synthetic data with a private MLflow backend, coverage of at least 85% | a broken rule or an untested one, an unpinned action |
| `train` | downloads the data, chooses one of three candidates and a penalty, trains the model, exports the champion and scores the example stored with it, writes both choices, the release, the warnings and the approval rates by group to the job summary, and compares them with RESULTS.md | changed data, a number that differs from RESULTS.md, a model that fails its gates, a model that cannot score its own example |
| `image` | builds the image with the champion inside, scans it with Trivy, writes an SBOM, runs it, deploys it to a kind cluster, calls it from outside, sends the cluster a privileged pod | a HIGH or CRITICAL vulnerability that an update would fix, an image that builds but cannot serve, a namespace that accepts the privileged pod |
| publish | on `main`, pushes the image that passed these checks (it is not rebuilt), waits until the registry returns its digest and signs its build provenance and SBOM | |
| `scorecard` | weekly and on `main`, runs the [OpenSSF Scorecard](https://github.com/ossf/scorecard) checks and uploads the results to code scanning | |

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
| Cross-validation and the one-standard-error rule choose the model | every candidate against the champion on the held-out rows | the held-out rows then judge one model per release, and a difference inside the noise does not buy complexity | [0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md) |
| Cost with a paired bootstrap decides promotion | a higher ROC AUC | ROC AUC ignores the decision: the same model costs 0.900 per applicant at 0.50 and 0.670 at 1/6 | [0003](docs/decisions/0003-promote-on-cost-with-a-paired-bootstrap.md) |
| Registry alias | registry stages | stages are deprecated in MLflow; an alias moves in one step and rolls back the same way | [0004](docs/decisions/0004-track-and-register-models-in-mlflow.md) |
| Model baked into the image | loading from the registry at start-up | one image tag is one model, and a registry outage cannot stop a deployment | [0005](docs/decisions/0005-bake-the-model-into-the-image.md) |
| Protected attributes excluded and audited | excluded only | removing a column does not remove its proxies, so the audit has to stay. It covers only groups the data records | [0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md) |
| A penalty in training on the approval gap by age among good applicants, and a warning about what remains | reporting only, reweighing, dropping inputs, thresholds by age group | it narrows the gap the most at equal cross-validated cost; thresholds by age would need each applicant's age and decide by it | [0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md) |
| PSI in a few lines of NumPy | Evidently | one formula is enough here, and it adds nothing to the image | [0008](docs/decisions/0008-compute-drift-with-psi-in-numpy.md) |
| SQLite tracking store | a tracking server | one developer; `MLFLOW_TRACKING_URI` points at a server without code changes | [0004](docs/decisions/0004-track-and-register-models-in-mlflow.md) |
| Reasons against the average over all applicants | the SHAP library, or the most common answer | the same result as SHAP for the served model, nothing added to the image, and an answer that is better than average is never a reason; it leaves out interactions between answers | [0020](docs/decisions/0020-give-reasons-against-the-average-applicant.md) |
| A made-up typical applicant as the MLflow input example | a row from the data | no real person's data is stored in the model or the image | [0022](docs/decisions/0022-use-a-synthetic-input-example.md) |
| Actions pinned to commit SHAs, updated after 7 days | version tags | a tag can be moved; a week gives time for a hijacked release to be found | [0011](docs/decisions/0011-pin-and-sign-the-supply-chain.md) |
| South German Credit | the Statlog copy of German Credit | the Statlog labels are wrong for many columns, so a reason built on them can be false | [0017](docs/decisions/0017-use-the-south-german-credit-release.md) |
| Authentication and rate limits left to a gateway | an API key checked by the service | there are no users, and a home-made key check would look like protection it does not give | [0023](docs/decisions/0023-leave-access-control-to-a-gateway.md) |
| Telemetry off (`MLFLOW_DISABLE_TELEMETRY`) | MLflow's default | a credit service should make no outbound calls nobody asked for | no record |

## Limitations

- 1,000 rows from 1973 to 1975: enough to exercise the pipeline, too few and too old to lend with.
- Bad credits are heavily oversampled. The 30% base rate and the predicted probabilities do not describe real applicants, and the 1/6 threshold is right only for a population like this sample. See the [datasheet](docs/datasheet.md).
- The 200 held-out rows are not fresh evidence. Earlier versions of this project scored all three candidates on them, and every release uses the same rows again.
- The one-standard-error rule can pass over a more complex model that is slightly better.
- Applicants under 26 are still approved less often (ratio 0.75), and the penalty makes the model underestimate their risk as a group. It was chosen on 83 good applicants under 26, so the ratios are uncertain.
- On the 200 held-out rows the penalty makes decisions more expensive: 0.670 per applicant against 0.570 without it. Over 50 random splits the average difference is 0.014. Against a champion without the penalty, this model would not be promoted.
- Groups under 50, such as foreign workers, are not judged at all.
- Using age in training is a legal question that a real lender would have to settle first.
- The registry in CI starts empty on every run. A comparison across releases needs a tracking server.
- No authentication, rate limit or TLS on the API. It needs a gateway in front, and there is none here ([API security](docs/api-security.md)).
- The [ML Test Score](docs/ml-test-score.md) is 2.5. Among other things, no second person reviews the code, no roll back was ever tried, and nothing reports the age of the served model.
- Drift is measured on inputs and scores. Without repayment outcomes, a change in their relation to default goes unseen.
- Retraining is started by a person.
- Reasons treat the answers as independent and leave out interactions. They match SHAP values only for an additive model on the log-odds scale, such as the served logistic regression.
- Some patterns in the data are not what a reader expects. Applicants with real estate have the highest bad rate of the property groups (44%). A reason says what the model learned from this sample and does not say what causes default.
- The data cannot tell the sexes apart, so nothing here shows whether decisions differ by sex ([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).

## Layout

```text
params.yaml        every setting that changes a run
src/credit_risk/   schema, data, validate, config, select, train, penalty, evaluate, explain, registry, export, serve, monitor, audit
tests/             168 tests, no network
scripts/           smoke test, check of RESULTS.md and traffic generator
deploy/k8s.yaml    Namespace, Deployment, Service, PodDisruptionBudget
docs/              standards and goals, ML Test Score, API security, datasheet, decision records, chart
.github/           CI and Scorecard workflows, Dependabot and pull request template
.devcontainer/     development environment
AGENTS.md          rules for coding agents
CONTRIBUTING.md    set-up, workflow, releases and Definition of Done
CHANGELOG.md       notable changes by version
```

MIT licence for the code. Data: South German Credit, [UCI dataset 522](https://archive.ics.uci.edu/dataset/522/south+german+credit), DOI [10.24432/C5X89F](https://doi.org/10.24432/C5X89F), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset is downloaded and not redistributed here.
