# Results

Measured on 24 Dec 2026 on a CPU laptop (Intel Core i7-10510U): Python 3.12.16, MLflow 3.18.0,
scikit-learn 1.7.2, pandas 2.3.3, pandera 0.36.0, FastAPI 0.165.0. CI uses the versions in `uv.lock`.
Data: South German Credit (UCI 522), 1,000 rows, 30% bad, held-out 20% (200 rows, stratified, seed 42).
The [datasheet](docs/datasheet.md) describes it. Sections marked "earlier data" were measured on the Statlog
copy of German Credit, which this project used before version 0.4.0. The tables on the cost gate, the cost of a review,
the share of bad applicants and the 17 answers were added on 25 Dec 2026, with MLflow 3.18.2.

Bad credits are oversampled in this data, so none of these figures describes real applicants.

## Model choice (`make pipeline`)

5-fold cross-validation repeated 10 times (seed 42), on the 800 training rows only. The cost is averaged for each
applicant over the repeats, and the standard error is that of the paired difference to the best, over applicants.

| Candidate, simplest first | Cost per applicant | Difference to the best | Standard error | Chosen |
|---|---|---|---|---|
| Baseline (base rate) | 0.700 | 0.152 | 0.038 | |
| Logistic regression | 0.558 | 0.010 | 0.022 | yes |
| Gradient boosting | 0.548 | 0.000 | 0.000 | |

Gradient boosting has the lowest cost, but logistic regression is within one standard error of it, so the simpler
model is chosen ([record 0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md)). It takes about
25 seconds on this laptop.

## Penalty choice (`make pipeline`)

A penalty on the gap by age among good applicants, compared on the same rows and folds
([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)):

| Penalty | Cost per applicant | Difference to the cheapest | Standard error | ROC AUC | Approval ratio by age | Ratio among good applicants | Chosen |
|---|---|---|---|---|---|---|---|
| 0 | 0.558 | 0.003 | 0.010 | 0.778 | 0.617 | 0.718 |  |
| 0.03 | 0.555 | 0.001 | 0.007 | 0.776 | 0.656 | 0.750 |  |
| 0.1 | 0.555 | 0.000 | 0.000 | 0.772 | 0.712 | 0.790 |  |
| 0.3 | 0.557 | 0.002 | 0.005 | 0.767 | 0.750 | 0.807 | yes |
| 1 | 0.568 | 0.013 | 0.008 | 0.764 | 0.773 | 0.818 |  |

Among the penalties whose cost is within one standard error of the cheapest, 0.3 is the smallest with a measured ratio of
0.80 or more among good applicants. A penalty of 1 costs too much. The ratio of 0.807 has a 95% bootstrap interval of 0.61
to 1.01, and it is 0.80 or more in 53% of the resamples (`make audit`). So the data does not show that the target is met.
The bootstrap resamples applicants and does not refit the model, so the real uncertainty is larger.

Reweighing the training rows and dropping one input at a time were measured on the same folds (`make audit`):

| Option | Cost per applicant | Approval ratio by age | Ratio among good applicants |
|---|---|---|---|
| Reweighing | 0.553 | 0.675 | 0.773 |
| Without housing (the best of the 17 inputs) | 0.551 | 0.642 | 0.747 |
| Without duration (the second best) | 0.569 | 0.630 | 0.738 |

[What each answer adds](#what-each-answer-adds-make-audit) has all 17.

`make audit` gives 0.615 and 0.715 for the model without a penalty, and this table 0.617 and 0.718. The two fits stop at
different tolerances, and that moves a few decisions at the threshold.

## Release (`make pipeline`)

The chosen model, trained on the 800 training rows and scored on the 200 held-out rows. The outcome is that of CI, where
the champion is the model of the published image
([record 0026](docs/decisions/0026-restore-the-champion-from-the-released-image.md)):

| Model | ROC AUC | Brier skill | Cost per applicant | Outcome |
|---|---|---|---|---|
| Logistic regression, penalty 0.3 | 0.736 | 0.148 | 0.670 | registered: does not beat champion v1: saves +0.000 per applicant, confidence 0.00 (needs 0.90) |

A first local run says "first model to pass the gates" instead, because a new local registry has no champion.

Doing without a model costs 0.700 (review everyone), so the cost gate on these rows is passed by 0.030. The settings are
those of the released model, so CI trains the same model again. It saves nothing, is refused, and the released model stays.
That is the expected result.

The penalty makes the decisions on these rows more expensive: 0.670 per applicant, against 0.570 without it (13 bad
applicants approved instead of 9). Cross-validation on the training rows shows no such difference. Over 50 random splits
the penalty costs 0.014 more on average (sd 0.040), and this split is the only one where it costs 0.10 or more. Under the
promotion rule, a champion without the penalty would stay: the saving is -0.100 (95% interval -0.21 to -0.01), with a
confidence of 0.01. The released model was published without this comparison: before version 1.1.0 the registry in CI
was empty in every run.

The held-out rows are now used for the gates and for the comparison with the champion, and no longer to choose
between candidates or penalties. They are not fresh evidence: earlier versions of this project scored all three
candidates on these same rows, and those results were known when the method was changed.

## Evidence for the cost gate (`make pipeline`)

The saving per applicant against the better policy without a model, which is to review everyone, with a 95% bootstrap
interval. The gate needs a confidence of 0.90 on the training rows
([record 0028](docs/decisions/0028-require-evidence-that-the-model-beats-no-model.md)):

| Rows | Saving | Low | High | Confidence |
|---|---|---|---|---|
| Training rows, out of fold | 0.143 | 0.064 | 0.217 | 1.00 |
| Held-out rows | 0.030 | -0.175 | 0.215 | 0.62 |

The training rows also chose the model and the penalty, so their figure is slightly optimistic, and it was known when the
gate was added. The held-out rows alone do not show that the model is cheaper than no model.

They are too few for it. Between two real candidates the paired standard deviation of the cost is 0.73 to 1.13 on these
200 rows, so a true saving of 0.11 to 0.17 per applicant is needed for an 80% chance to pass the 0.90 rule of a promotion.
That is a fifth to almost a third of what the model costs, so a smaller real improvement will often be refused.

## Approval and calibration by group (`make pipeline`)

Out-of-fold decisions of the released model for the training rows, by the same splits as the model choice, averaged over
the 10 repeats. A ratio is the approval rate divided by the highest rate within the same attribute. A group under 50 is
shown, but it is not judged and is never the reference; for the second ratio the 50 are good applicants.

| Group | Size | Approval rate | Ratio | Good applicants | Approval rate | Ratio | Predicted risk | Observed |
|---|---|---|---|---|---|---|---|---|
| Age 26 and over | 654 | 0.423 | 1.000 | 477 | 0.530 | 1.000 | 0.291 | 0.271 |
| Age under 26 | 146 | 0.317 | 0.750 | 83 | 0.428 | 0.807 | 0.342 | 0.432 |
| Foreign worker: no | 769 | 0.401 | 1.000 | 532 | 0.515 | 1.000 | 0.302 | 0.308 |
| Foreign worker: yes | 31 | 0.474 | too small | 28 | 0.500 | too small | 0.259 | 0.097 |
| Personal status: female: non-single or male: single | 246 | 0.419 | 1.000 | 156 | 0.573 | 1.000 | 0.293 | 0.366 |
| Personal status: female: single | 77 | 0.412 | 0.982 | 58 | 0.455 | 0.794 | 0.240 | 0.247 |
| Personal status: male: divorced/separated | 42 | 0.326 | too small | 25 | 0.512 | too small | 0.323 | 0.405 |
| Personal status: male: married/widowed | 435 | 0.401 | 0.957 | 321 | 0.497 | 0.868 | 0.313 | 0.262 |

Two judged ratios are below the target of 0.80 and are published as warnings: age under 26 among all applicants (0.750), and
"female: single" among good applicants (0.794, on 58 people). Without the penalty the second one is 0.856.

## Calibration warnings (`make pipeline`)

The same predictions, tested for a fit between predicted and observed risk. The distance is the observed bad rate minus the
mean predicted risk `p`, in standard errors `sqrt(p * (1 - p) / n)`. Above 1.96 in either direction it is a warning, which
never blocks a release ([record 0024](docs/decisions/0024-warn-about-calibration-by-group.md)).

| Group | Size | Predicted risk | Observed | Standard errors apart | Warning |
|---|---|---|---|---|---|
| Age 26 and over | 654 | 0.291 | 0.271 | -1.14 | |
| Age under 26 | 146 | 0.342 | 0.432 | 2.27 | yes |
| Foreign worker: no | 769 | 0.302 | 0.308 | 0.38 | |
| Foreign worker: yes | 31 | 0.259 | 0.097 | too small | |
| Personal status: female: non-single or male: single | 246 | 0.293 | 0.366 | 2.51 | yes |
| Personal status: female: single | 77 | 0.240 | 0.247 | 0.14 | |
| Personal status: male: divorced/separated | 42 | 0.323 | 0.405 | too small | |
| Personal status: male: married/widowed | 435 | 0.313 | 0.262 | -2.28 | yes |

- The risk of applicants under 26 and of the group "female: non-single or male: single" is underestimated, so more of them are
  approved who then have a bad outcome. Without the penalty the model predicts 0.380 for applicants under 26.
- The risk of "male: married/widowed" is overestimated, so more of them are sent to review than their outcomes justify.

Each group is tested by itself, so about one well calibrated group in twenty is flagged by chance. The groups also share
applicants, so the three warnings are not three independent findings. The formula treats applicants as independent and takes
the predictions as given: this is a screen and no proof.

## Reasons

The example in the README. The first two columns use the same model, without a penalty (default probability 0.0697), so they
show what the method of [record 0020](docs/decisions/0020-give-reasons-against-the-average-applicant.md) changes. The last
one is the released model (0.0818). All three decide `approve`.

| Answer | Against the most common answer (0.4.0) | Against the average, no penalty | Against the average, as released |
|---|---|---|---|
| Account status: < 0 DM | 0.0516 | 0.0268 | 0.0262 |
| Number of credits: 2-3 | 0.0263 | 0.0182 | 0.0242 |
| Property: car or other | 0.0174 | 0.0095 | 0.0105 |

The order is the same here. What changes is who gets a reason. In the released model, the account status moves the log-odds
of default like this:

| Account status | Bad rate | Effect on the log-odds | Can be a reason |
|---|---|---|---|
| No checking account | 0.493 | +0.739 | yes |
| < 0 DM | 0.390 | +0.415 | yes |
| 0 <= x < 200 DM | 0.222 | -0.287 | no, it was before |
| >= 200 DM or salary for at least 1 year | 0.117 | -0.755 | no |

Account status is now a reason for 508 of the 1,000 applicants. In 0.4.0 it was a reason for 606.

Time for one request to a local API with the README's example, 500 requests to each version in turn, run twice:

| | Median | 95th percentile |
|---|---|---|
| Before | 12.8 and 13.1 ms | 14.5 and 14.7 ms |
| After | 13.5 and 14.0 ms | 15.1 and 15.8 ms |

The new method adds 0.7 to 0.9 ms at the median. The model scores 103 rows per request instead of up to 18, in one
call. The laptop was running other work at the time.

## Decision policies (`make audit`)

On the 200 held-out rows:

| Policy | Cost per applicant | Approved | Bad applicants approved |
|---|---|---|---|
| Approve everyone | 1.500 | 100% | 60 of 60 |
| Review everyone | 0.700 | 0% | 0 of 60 |
| Released model at 0.50 | 0.900 | 79.0% | 33 of 60 |
| Released model at 1/6 | 0.670 | 42.0% | 13 of 60 |

Over 50 random splits of the same size (seeds 0 to 49, so the fixed split with seed 42 is one of them):

| | |
|---|---|
| Mean cost at 0.50 / at 1/6 / review everyone | 0.941 / 0.588 / 0.700 |
| Mean cost at 1/6 without the penalty | 0.573 |
| Cost of the penalty | +0.014 (sd 0.040), 0.10 or more in 1 of 50 |
| 1/6 cheaper than 0.50 | 50 of 50 |
| 0.50 worse than reviewing everyone | 50 of 50 |
| 1/6 cheaper than reviewing everyone | 48 of 50 |
| ROC AUC, logistic regression without the penalty minus gradient boosting | -0.014 (sd 0.020), higher in 11 of 50 |

The splits overlap, so these counts describe stability and are not a significance test.

## When the model is worth using (`make audit`)

All costs above rest on an assumption: a review of a bad applicant is counted as free, a review of a good one costs 1, and
the reviewer never errs. In the source of the data the 1 is for classing a good customer as bad
([record 0027](docs/decisions/0027-say-what-a-review-is-assumed-to-cost.md)). Below, a review costs `r` in staff time for
every applicant, and `g` more for a good one. Approving a bad applicant costs 5. Out-of-fold decisions on the 800 training
rows, with the released threshold of 1/6:

| g | r | Released model | Review everyone | Approve everyone | Cheapest |
|---|---|---|---|---|---|
| 0 | 0 | 0.217 | 0.000 | 1.500 | review everyone |
| 0 | 0.1 | 0.277 | 0.100 | 1.500 | review everyone |
| 0 | 0.25 | 0.367 | 0.250 | 1.500 | review everyone |
| 0 | 0.5 | 0.516 | 0.500 | 1.500 | review everyone |
| 0 | 1 | 0.814 | 1.000 | 1.500 | released model |
| 1 | 0 (the cost matrix) | 0.557 | 0.700 | 1.500 | released model |
| 1 | 0.1 | 0.617 | 0.800 | 1.500 | released model |
| 1 | 0.25 | 0.706 | 0.950 | 1.500 | released model |
| 1 | 0.5 | 0.855 | 1.200 | 1.500 | released model |
| 1 | 1 | 1.153 | 1.700 | 1.500 | released model |

The model beats reviewing everyone if `0.36 * g + 0.40 * r > 0.22`. If a review costs only staff time (`g = 0`), that means
`r > 0.54`, or 11% of the loss from one bad loan. Below that, the model is not worth using.

The rows have 30% bad applicants because bad ones were oversampled. The same decisions, reweighted to other shares, with the
costs of the matrix:

| Share of bad applicants | Released model | With corrected probabilities | Review everyone | Approve everyone |
|---|---|---|---|---|
| 30% | 0.557 | 0.557 | 0.700 | 1.500 |
| 10% | 0.509 | 0.399 | 0.900 | 0.500 |
| 5% | 0.497 | 0.236 | 0.950 | 0.250 |
| 2% | 0.490 | 0.104 | 0.980 | 0.100 |

Below about 10% bad applicants the released threshold is worse than approving everyone. Correcting the probabilities for the
real share repairs most of that, but at 5% it is only just cheaper than approving everyone, and at 2% it is not. The service
does not make this correction.

## What each answer adds (`make audit`)

Logistic regression without the penalty, on the training rows and folds of the model choice, with one answer left out at a
time. The ratios compare applicants under 26 with the others.

| Answers | Cost per applicant | ROC AUC | Approval ratio by age | Ratio among good applicants |
|---|---|---|---|---|
| All 17 | 0.558 | 0.778 | 0.615 | 0.715 |
| Without housing | 0.551 | 0.777 | 0.642 | 0.747 |
| Without duration | 0.569 | 0.772 | 0.630 | 0.738 |
| Without telephone | 0.560 | 0.776 | 0.635 | 0.732 |
| Without people_liable | 0.557 | 0.779 | 0.624 | 0.726 |
| Without status | 0.588 | 0.741 | 0.650 | 0.717 |
| Without employment_duration | 0.568 | 0.778 | 0.632 | 0.716 |
| Without amount | 0.557 | 0.776 | 0.631 | 0.714 |
| Without number_credits | 0.552 | 0.779 | 0.621 | 0.710 |
| Without other_debtors | 0.552 | 0.778 | 0.604 | 0.709 |
| Without installment_rate | 0.544 | 0.781 | 0.608 | 0.701 |
| Without credit_history | 0.564 | 0.768 | 0.609 | 0.701 |
| Without property | 0.552 | 0.780 | 0.608 | 0.700 |
| Without present_residence | 0.552 | 0.781 | 0.598 | 0.696 |
| Without job | 0.558 | 0.780 | 0.604 | 0.690 |
| Without other_installment_plans | 0.556 | 0.778 | 0.597 | 0.689 |
| Without purpose | 0.578 | 0.766 | 0.574 | 0.663 |
| Without savings | 0.582 | 0.768 | 0.590 | 0.661 |
| Only status, duration and credit_history | 0.566 | 0.765 | 0.544 | 0.590 |
| The same three, with the penalty of 0.3 | 0.573 | 0.758 | 0.543 | 0.628 |

Ten of the 17 can be left out, one at a time, without a higher cost. No single answer changes the cost by more than 0.030. The
three answers alone cost 0.566, against 0.557 for the released model, so the other 14 add little to the cost. They add a lot to
the ratio by age: 0.59 among good applicants with three answers, 0.63 with the penalty, and 0.807 (interval 0.61 to 1.01) for the
released model. That is why the three are not a candidate. They were picked after the data had been seen, so their figures are
optimistic.

## Protected attributes (`make audit`)

| | All 20 columns | Without personal status, age, foreign worker | As released, penalty 0.3 |
|---|---|---|---|
| Hold-out ROC AUC | 0.742 | 0.746 | 0.736 |
| 5x5 cross-validated ROC AUC | 0.776 (sd 0.027) | 0.770 (sd 0.028) | 0.762 (sd 0.027) |

Approval ratios by group, out of fold for all 1,000 applicants, averaged over the 10 repeats of the model choice. The groups
are the ones the data records, and none of them gives a figure by sex
([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)). "If good" is the ratio among good
applicants.

| Group | Size | Good | All columns | If good | Without protected | If good | As released | If good |
|---|---|---|---|---|---|---|---|---|
| Age 26 and over | 810 | 590 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Age under 26 | 190 | 110 | 0.624 | 0.709 | 0.708 | 0.814 | 0.852 | 0.925 |
| Foreign worker: no | 963 | 667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Foreign worker: yes | 37 | 33 | too small | too small | too small | too small | too small | too small |
| Personal status: female: non-single or male: single | 310 | 201 | 0.721 | 0.813 | 0.971 | 1.000 | 0.977 | 1.000 |
| Personal status: female: single | 92 | 67 | 0.760 | 0.711 | 0.969 | 0.865 | 1.000 | 0.850 |
| Personal status: male: divorced/separated | 50 | 30 | 0.551 | too small | 0.819 | too small | 0.814 | too small |
| Personal status: male: married/widowed | 548 | 402 | 1.000 | 1.000 | 1.000 | 0.932 | 0.949 | 0.893 |

The ratios by age are higher here than on the 800 training rows, with and without the penalty (0.925 against 0.807 among good
applicants, as released). That shows how much they depend on who is in the sample. The warnings use the training rows. On
all 1,000 applicants the released model predicts a mean risk of 0.328 for the under-26 group, against 0.421 observed.

## Old and new data

| Logistic regression, without protected attributes or a penalty | Statlog copy (29 Nov 2026) | South German Credit |
|---|---|---|
| 5x5 cross-validated ROC AUC | 0.782 (sd 0.025) | 0.770 (sd 0.028) |
| Hold-out ROC AUC | 0.799 | 0.746 |
| Hold-out Brier skill | 0.254 | 0.150 |
| Hold-out cost per applicant | 0.575 | 0.570 |
| Gradient boosting against the champion, as versions before 0.5.0 compared them | refused, confidence 0.37 | refused, confidence 0.14 |

Only the cross-validated figures compare, and their difference is well inside the noise. The rows are in
another order in the new file, so the same seed holds out other applicants. The hold-out figures therefore
measure two different samples of 200. The correction makes the labels true. It does not make the model better.

## Drift

400 applicants sent to the running API, then `python -m credit_risk.monitor` on its prediction log:

| Traffic | Highest PSI | Exit code |
|---|---|---|
| Sampled from the same dataset | purpose 0.020, amount 0.016, score 0.018 | 0 |
| Loan amounts x1.8, durations +12 months | duration 2.368, amount 0.580, score 0.146 | 1 |

Most of the first sample is training data, so it only shows that the check stays quiet when nothing changed.
The score figures were computed again for the released model, with the same 400 applicants and without the API.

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
