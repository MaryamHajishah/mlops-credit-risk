# Results

Measured on 29 Nov 2026 on a CPU laptop (Intel Core i7-10510U): Python 3.12.16, MLflow 3.18.0,
scikit-learn 1.7.2, pandas 2.3.3, pandera 0.36.0, FastAPI 0.165.0. The exact environment is in `uv.lock`.
Data: OpenML `credit-g`, 1,000 rows, 30% bad, held-out 20% (200 rows, stratified, seed 42).

## Training and promotion (`make pipeline`)

| Candidate | ROC AUC | PR AUC | Brier skill | Precision | Recall | Cost per applicant | Outcome |
|---|---|---|---|---|---|---|---|
| Baseline (base rate) | 0.500 | 0.300 | 0.000 | 0.300 | 1.000 | 0.700 | rejected by three gates |
| Logistic regression | 0.799 | 0.645 | 0.254 | 0.409 | 0.867 | 0.575 | registered, promoted |
| Gradient boosting | 0.786 | 0.622 | 0.243 | 0.420 | 0.833 | 0.595 | registered, refused: confidence 0.37, 0.90 needed |

Precision and recall are at the 1/6 threshold. Doing without a model costs 0.700 (review everyone).

Training the champion's configuration a second time gives a saving of 0.000 and a confidence of 0.00, so
the alias does not move.

## Decision policies (`make audit`)

On the 200 held-out rows:

| Policy | Cost per applicant | Approved | Bad applicants approved |
|---|---|---|---|
| Approve everyone | 1.500 | 100% | 60 of 60 |
| Review everyone | 0.700 | 0% | 0 of 60 |
| Logistic regression at 0.50 | 0.755 | 75.5% | 27 of 60 |
| Logistic regression at 1/6 | 0.575 | 36.5% | 8 of 60 |

Over 50 random splits of the same size:

| | |
|---|---|
| Mean cost at 0.50 / at 1/6 / review everyone | 0.885 / 0.552 / 0.700 |
| 1/6 cheaper than 0.50 | 50 of 50 |
| 0.50 worse than reviewing everyone | 49 of 50 |
| 1/6 cheaper than reviewing everyone | 46 of 50 |
| ROC AUC, logistic regression minus gradient boosting | +0.001 (sd 0.019), higher in 25 of 50 |

The splits overlap, so these counts describe stability and are not a significance test.

## Protected attributes (`make audit`)

**The approval rates by sex are not valid.** The dataset cannot tell the sexes apart, see [decision record 0006](docs/decisions/0006-exclude-and-audit-protected-attributes.md).

| | All 20 columns | Without sex/marital status, age, foreign worker |
|---|---|---|
| Hold-out ROC AUC | 0.804 | 0.799 |
| 5x5 cross-validated ROC AUC | 0.786 (sd 0.026) | 0.782 (sd 0.025) |
| Approval rate, female / male | 0.355 / 0.448 | 0.403 / 0.400 |
| Approval rate, under 26 / 26 and over | 0.253 / 0.458 | 0.284 / 0.428 |

## Image and Kubernetes

| Check | Result |
|---|---|
| Image size | 561 MB (the first version was 936 MB) |
| `make smoke` on the image alone, no registry and no mount | ready, scores the example at 0.0516 (`approve`), three invalid requests get 422, `/metrics` answers |
| Runs as | user 1000; training packages such as pandera are not in the image |
| `deploy/k8s.yaml` on kind | rollout of 2 replicas completed, the same checks pass through the Service |
| Read-only root file system | writing to `/app` fails with `Read-only file system` |

## Drift

400 applicants sent to the running API, then `python -m credit_risk.monitor` on its prediction log:

| Traffic | Highest PSI | Exit code |
|---|---|---|
| Sampled from the same dataset | score 0.028, employment 0.013 | 0 |
| Loan amounts x1.8, durations +12 months | duration 2.313, credit_amount 0.550, score 0.235 | 1 |

Most of the first sample is training data, so it only shows that the check stays quiet when nothing changed.
The live gauge on `/metrics` read 0.026 after the same traffic.

## First version compared with this one

The first version (17 Nov 2026) promoted a logistic regression with a ROC AUC of 0.804 at a 0.50
threshold. Reviewing it turned up these problems, all fixed here and covered by tests:

| Problem | Evidence | Now |
|---|---|---|
| The released decisions cost more than no model | 0.78 per applicant, 0.70 for reviewing everyone | cost gate, threshold from the cost matrix |
| Promotion on noise | 0.804 against 0.794, bootstrap interval of the difference -0.04 to +0.05 | paired bootstrap on cost, 0.90 confidence |
| A registry error promoted any model | `except Exception: best = -1` | errors stop the run |
| The champion was compared by a stored metric | a worse model won on another split | the champion is scored again on the same rows |
| Missing categories passed validation | an empty cell became the text `nan` | checked before any conversion |
| The API accepted any text as a category | `purpose: banana` was approved | 422 |
| The image contained no model | `/health` returned 503 | the champion is inside, CI runs the image |
| A test that could not fail | it changed a model that was not in use | the settings under test are set in the test |

## Upgrading the first version's registry

On a copy of the first version's `mlflow.db` (versions 1 to 3), after `mlflow db upgrade`:

| Version | Model | Outcome |
|---|---|---|
| 4 | logistic regression, 1/6 threshold, no protected attributes | beats champion v3: saves 0.205 per applicant, confidence 0.97, promoted |
| 5 | gradient boosting | does not beat champion v4: confidence 0.37 |

## Not run

- A remote MLflow tracking server: the registry is a local SQLite file.
- A cloud or multi-node Kubernetes cluster: only a local kind cluster with one node.
- Automatic retraining.
