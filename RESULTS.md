# Results

Measured on 23 Dec 2026 on a CPU laptop (Intel Core i7-10510U): Python 3.12.16, MLflow 3.18.0,
scikit-learn 1.7.2, pandas 2.3.3, pandera 0.36.0, FastAPI 0.165.0. CI uses the versions in `uv.lock`.
Data: South German Credit (UCI 522), 1,000 rows, 30% bad, held-out 20% (200 rows, stratified, seed 42).
The [datasheet](docs/datasheet.md) describes it. Sections marked "earlier data" were measured on the Statlog
copy of German Credit, which this project used before version 0.4.0.

Bad credits are oversampled in this data, so none of these figures describes real applicants.

## Training and promotion (`make pipeline`)

| Candidate | ROC AUC | PR AUC | Brier skill | Precision | Recall | Cost per applicant | Outcome |
|---|---|---|---|---|---|---|---|
| Baseline (base rate) | 0.500 | 0.300 | 0.000 | 0.300 | 1.000 | 0.700 | rejected by three gates |
| Logistic regression | 0.746 | 0.597 | 0.150 | 0.425 | 0.850 | 0.570 | registered, promoted |
| Gradient boosting | 0.786 | 0.685 | 0.253 | 0.403 | 0.800 | 0.655 | registered, refused: confidence 0.14, 0.90 needed |

Precision and recall are at the 1/6 threshold. Doing without a model costs 0.700 (review everyone).

Gradient boosting ranks applicants better and has better probabilities overall, but at the 1/6 threshold its
decisions cost 0.085 more per applicant. Cost decides the release, so it is refused. Logistic regression is
promoted without a comparison, because it is the first model to pass the gates in an empty registry.

Training the champion's configuration a second time gives a saving of 0.000 and a confidence of 0.00, so
the alias does not move.

## Decision policies (`make audit`)

On the 200 held-out rows:

| Policy | Cost per applicant | Approved | Bad applicants approved |
|---|---|---|---|
| Approve everyone | 1.500 | 100% | 60 of 60 |
| Review everyone | 0.700 | 0% | 0 of 60 |
| Logistic regression at 0.50 | 0.855 | 77.5% | 31 of 60 |
| Logistic regression at 1/6 | 0.570 | 40.0% | 9 of 60 |

Over 50 random splits of the same size:

| | |
|---|---|
| Mean cost at 0.50 / at 1/6 / review everyone | 0.910 / 0.573 / 0.700 |
| 1/6 cheaper than 0.50 | 50 of 50 |
| 0.50 worse than reviewing everyone | 50 of 50 |
| 1/6 cheaper than reviewing everyone | 47 of 50 |
| ROC AUC, logistic regression minus gradient boosting | -0.014 (sd 0.020), higher in 11 of 50 |

The splits overlap, so these counts describe stability and are not a significance test.

## Protected attributes (`make audit`)

| | All 20 columns | Without personal status, age, foreign worker |
|---|---|---|
| Hold-out ROC AUC | 0.742 | 0.746 |
| 5x5 cross-validated ROC AUC | 0.776 (sd 0.027) | 0.770 (sd 0.028) |

Decisions by group, from out-of-fold predictions for all 1,000 applicants. The ratio is the approval rate
divided by the highest rate within the same attribute. A group under 50 rows is too small to judge. The groups
are the ones the data records, and none of them gives a figure by sex
([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).

| Group | Size | Bad rate | Approval rate, all columns | Ratio | Approval rate, as released | Ratio |
|---|---|---|---|---|---|---|
| Age 26 and over | 810 | 0.272 | 0.463 | 1.000 | 0.436 | 1.000 |
| Age under 26 | 190 | 0.421 | 0.284 | 0.614 | 0.289 | 0.664 |
| Foreign worker: no | 963 | 0.307 | 0.417 | 0.572 | 0.407 | 0.941 |
| Foreign worker: yes (too small to judge) | 37 | 0.108 | 0.730 | 1.000 | 0.432 | 1.000 |
| Personal status: female: non-single or male: single | 310 | 0.352 | 0.381 | 0.790 | 0.413 | 1.000 |
| Personal status: female: single | 92 | 0.272 | 0.359 | 0.745 | 0.391 | 0.948 |
| Personal status: male: divorced/separated | 50 | 0.400 | 0.280 | 0.581 | 0.360 | 0.872 |
| Personal status: male: married/widowed | 548 | 0.266 | 0.482 | 1.000 | 0.412 | 0.999 |

The foreign-worker ratios divide by the rate of the small group, so they cannot be judged either.

## Old and new data

| Logistic regression, without protected attributes | Statlog copy (29 Nov 2026) | South German Credit |
|---|---|---|
| 5x5 cross-validated ROC AUC | 0.782 (sd 0.025) | 0.770 (sd 0.028) |
| Hold-out ROC AUC | 0.799 | 0.746 |
| Hold-out Brier skill | 0.254 | 0.150 |
| Hold-out cost per applicant | 0.575 | 0.570 |
| Gradient boosting against the champion | refused, confidence 0.37 | refused, confidence 0.14 |

Only the cross-validated figures compare, and their difference is well inside the noise. The rows are in
another order in the new file, so the same seed holds out other applicants. The hold-out figures therefore
measure two different samples of 200. The correction makes the labels true. It does not make the model better.

## Drift

400 applicants sent to the running API, then `python -m credit_risk.monitor` on its prediction log:

| Traffic | Highest PSI | Exit code |
|---|---|---|
| Sampled from the same dataset | purpose 0.020, amount 0.016, score 0.014 | 0 |
| Loan amounts x1.8, durations +12 months | duration 2.368, amount 0.580, score 0.141 | 1 |

Most of the first sample is training data, so it only shows that the check stays quiet when nothing changed.
The live gauge on `/metrics` read 0.014 after the same traffic.

## Image and Kubernetes (earlier data)

Measured on 29 Nov 2026 with the model of that time. The `image` job in CI repeats the smoke test and the kind
deployment on every pull request.

| Check | Result |
|---|---|
| Image size | 561 MB (the first version was 936 MB) |
| `make smoke` on the image alone, no registry and no mount | ready, scores the example at 0.0516 (`approve`), three invalid requests get 422, `/metrics` answers |
| Runs as | user 1000; training packages such as pandera are not in the image |
| `deploy/k8s.yaml` on kind | rollout of 2 replicas completed, the same checks pass through the Service |
| Read-only root file system | writing to `/app` fails with `Read-only file system` |

## First version compared with the second (earlier data)

The first version (17 Nov 2026) promoted a logistic regression with a ROC AUC of 0.804 at a 0.50
threshold. Reviewing it turned up these problems, all fixed since and covered by tests:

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

## Upgrading the first version's registry (earlier data)

On a copy of the first version's `mlflow.db` (versions 1 to 3), after `mlflow db upgrade`:

| Version | Model | Outcome |
|---|---|---|
| 4 | logistic regression, 1/6 threshold, no protected attributes | beats champion v3: saves 0.205 per applicant, confidence 0.97, promoted |
| 5 | gradient boosting | does not beat champion v4: confidence 0.37 |

Models of the earlier data stay under the name `credit-risk`. They cannot score the new columns, so the new
models are registered as `credit-risk-sgc`.

## Not run

- A remote MLflow tracking server: the registry is a local SQLite file.
- A cloud or multi-node Kubernetes cluster: only a local kind cluster with one node.
- Automatic retraining.
