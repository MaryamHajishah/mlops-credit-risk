# Results

Measured on 24 and 25 December 2026 on a laptop and in a cloud sandbox. CI compares the tables marked `make pipeline` with its own run ([check_results.py](scripts/check_results.py)). The rest was measured by hand.

1,000 applicants, 30% bad, 200 held out (seed 42). Bad credits are oversampled, so no figure describes real applicants. Costs are per applicant: 5 for approving a bad one, 1 for reviewing a good one. A review of a bad applicant counts as free.

Earlier versions: [v1.0.0](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.0.0/RESULTS.md#old-and-new-data) has the earlier data, and [v1.1.0](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.1.0/RESULTS.md#when-the-model-is-worth-using-make-audit) longer tables.

## Released models

Each row is measured on the exported files of that release, on the 200 held-out rows. It is a record: a later run does not change it. The current comparison is in `dist/manifest.json` and in the summary of the CI run.

| Version | Run | Files | Held-out cost | Sent to review | Bad approved |
|---|---|---|---|---|---|
| v1 | `f29262edbef64e3297861a7735b272b4` | `56101e81005d727b` | 0.670 | 116 of 200 | 13 of 60 |

Reviewing everyone costs 0.700. That is 134 units against 140, so two more bad approvals would erase the difference.

v1 was released before CI made a comparison. A plain logistic regression without the penalty costs 0.570 on these rows and would have beaten it (cheaper in 0.98 of the resamples). Its recipe is not stored in its files, so its out-of-fold figures are unavailable. Training today's recipe again gives a model with the same decision for each of the 200, and the tables below are about that model.

## Model choice (`make pipeline`)

5-fold cross-validation, repeated 10 times, on the 800 training rows:

| Candidate | Cost | Difference | Standard error | Chosen |
|---|---|---|---|---|
| Baseline (base rate) | 0.700 | 0.152 | 0.038 |  |
| Logistic regression | 0.558 | 0.010 | 0.022 | yes |
| Gradient boosting | 0.548 | 0.000 | 0.000 |  |

The simplest within one standard error of the best is chosen ([record 0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md)).

## Penalty choice (`make pipeline`)

On the same folds. The ratios are the lower approval rate of the two age groups divided by the higher ([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)).

| Penalty | Cost | Difference | Standard error | ROC AUC | Ratio by age | Ratio among good | Chosen |
|---|---|---|---|---|---|---|---|
| 0 | 0.558 | 0.003 | 0.010 | 0.778 | 0.617 | 0.718 |  |
| 0.03 | 0.555 | 0.001 | 0.007 | 0.776 | 0.656 | 0.750 |  |
| 0.1 | 0.555 | 0.000 | 0.000 | 0.772 | 0.712 | 0.790 |  |
| 0.3 | 0.557 | 0.002 | 0.005 | 0.767 | 0.750 | 0.807 | yes |
| 1 | 0.568 | 0.013 | 0.008 | 0.764 | 0.773 | 0.818 |  |

0.3 is the smallest penalty that measures 0.80 or more at about the lowest cost.

## Challenger on the held-out rows (`make pipeline`)

| Recipe | ROC AUC | Brier skill | Cost | Sent to review | Bad approved |
|---|---|---|---|---|---|
| Logistic regression, penalty 0.3 | 0.736 | 0.148 | 0.670 | 116 of 200 | 13 of 60 |

A regression check: it shows whether a change broke something. These rows are not fresh evidence, because earlier versions scored all candidates on them.

On them the penalty makes decisions more expensive: 0.670 against 0.570 without it. Over 50 random splits it costs 0.014 more on average (sd 0.040), and only this split reaches 0.10.

## Saving over no model (`make pipeline`)

Against reviewing everyone, with a 95% interval. The last column is the share of 5,000 resamples of the applicants in which the model costs less. The gate needs 0.90 on the training rows.

| Rows | Saving | Low | High | Resamples with a saving |
|---|---|---|---|---|
| Training rows, out of fold | 0.143 | 0.064 | 0.217 | >0.99 |
| Held-out rows | 0.030 | -0.175 | 0.215 | 0.62 |

The share is not the probability that the saving is real. The training rows also chose the model and the penalty, so their figure flatters it ([record 0030](docs/decisions/0030-say-what-the-evidence-for-a-saving-is.md)). The held-out rows alone do not show that the model beats no model.

## The whole selection in outer folds (`make audit`)

The figures above come from the folds that made the choice. Here the whole selection is made again inside each of 5 outer training parts, for 3 seeds, and judged on training rows that it never saw. It takes about five minutes: `MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run python -m credit_risk.audit --nested`.

| Cost on unseen rows | Best policy without a model | Saving, with a 95% interval | Resamples with a saving |
|---|---|---|---|
| 0.579 | 0.700 | 0.121 (0.038 to 0.200) | >0.99 |

The saving is smaller than the 0.143 above. The choice is not stable: penalty 0.3 won in 2 of the 15 parts, 0.1 and 1 in 4 each, 0.03 in 2, 0 in 1, and gradient boosting in 2. So this describes the procedure and not the released model, and it is still the same 800 people.

## Decisions by group (`make pipeline`)

Out-of-fold decisions on the training rows. "Good" and "Bad" are the applicants with that outcome. Each ratio is to the highest rate of the attribute. Groups under 50 are not judged.

| Group | Size | Approved | Ratio | Good | Good approved | Ratio among good | Bad | Bad approved |
|---|---|---|---|---|---|---|---|---|
| Age 26 and over | 654 | 0.423 | 1.000 | 477 | 0.530 | 1.000 | 177 | 0.136 |
| Age under 26 | 146 | 0.317 | 0.750 | 83 | 0.428 | 0.807 | 63 | 0.171 |
| Foreign worker: no | 769 | 0.401 | 1.000 | 532 | 0.515 | 1.000 | 237 | 0.144 |
| Foreign worker: yes | 31 | 0.474 | too small | 28 | 0.500 | too small | 3 | 0.233 |
| Personal status: female: non-single or male: single | 246 | 0.419 | 1.000 | 156 | 0.573 | 1.000 | 90 | 0.152 |
| Personal status: female: single | 77 | 0.412 | 0.982 | 58 | 0.455 | 0.794 | 19 | 0.279 |
| Personal status: male: divorced/separated | 42 | 0.326 | too small | 25 | 0.512 | too small | 17 | 0.053 |
| Personal status: male: married/widowed | 435 | 0.401 | 0.957 | 321 | 0.497 | 0.868 | 114 | 0.131 |

Two ratios below 0.80 give a warning: under 26 (0.750), and "female: single" among good applicants (0.794 on 58 people, 0.856 without the penalty).

What the penalty does by age, on the same folds:

| Outcome | Age | People | Approved, no penalty | Approved, penalty 0.3 |
|---|---|---|---|---|
| good | under 26 | 83 | 0.400 | 0.428 |
| good | 26 and over | 477 | 0.559 | 0.530 |
| bad | under 26 | 63 | 0.119 | 0.171 |
| bad | 26 and over | 177 | 0.168 | 0.136 |

So more young applicants who repay get a credit, and more young ones who do not. Good applicants under 26 are approved at 0.807 of the rate of the older ones. This ratio has a direction, and its 95% interval is 0.61 to 1.01. It is 0.80 or more in 53% of the resamples, so the target is not shown to be met. The model is not refitted in them, so the real uncertainty is larger.

## Calibration by group (`make pipeline`)

A warning means more than 1.96 standard errors between observed and predicted risk ([record 0024](docs/decisions/0024-warn-about-calibration-by-group.md)).

| Group | Size | Predicted | Observed | Standard errors | Warning |
|---|---|---|---|---|---|
| Age 26 and over | 654 | 0.291 | 0.271 | -1.14 |  |
| Age under 26 | 146 | 0.342 | 0.432 | 2.27 | yes |
| Foreign worker: no | 769 | 0.302 | 0.308 | 0.38 |  |
| Foreign worker: yes | 31 | 0.259 | 0.097 | too small |  |
| Personal status: female: non-single or male: single | 246 | 0.293 | 0.366 | 2.51 | yes |
| Personal status: female: single | 77 | 0.240 | 0.247 | 0.14 |  |
| Personal status: male: divorced/separated | 42 | 0.323 | 0.405 | too small |  |
| Personal status: male: married/widowed | 435 | 0.313 | 0.262 | -2.28 | yes |

About one well calibrated group in twenty is flagged by chance. The groups overlap, and the test treats applicants as independent and predictions as given. It is a screen, not proof.

## Reasons

The example applicant gets 0.0818 and `approve`. Its risk-raising factors are account status (0.0262), number of credits (0.0242) and property (0.0105). Each number is how much the probability rises with that answer alone, compared with the average applicant. They do not add up to the score, and they are not causes.

In version 1.1.0 the median response took 13.5 to 14.0 ms on a busy laptop.

## Decision policies (`make audit`)

On the held-out rows, approving everyone costs 1.500 and reviewing everyone 0.700. The released model costs 0.670 at 1/6 and 0.900 at 0.50, where it approves 33 of the 60 bad applicants.

The chart uses out-of-fold decisions for all 1,000 applicants, so its figures differ from those of the 200 held-out ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.svg">
  <img alt="Cost per applicant by decision threshold. The usual 0.50 costs more than reviewing everyone, the threshold taken from the costs less." src="docs/img/cost-light.svg" width="640">
</picture>

Over 50 random splits the mean cost is 0.588 at 1/6 and 0.941 at 0.50. 1/6 beat 0.50 in all 50 and reviewing everyone in 48. The splits overlap, so this is not a significance test.

## When the model is worth using (`make audit`)

The costs assume that a review of a bad applicant is free and that the reviewer never errs ([record 0027](docs/decisions/0027-say-what-a-review-is-assumed-to-cost.md)). Here a review costs `r` in staff time, and `g` more for a good applicant (`g = 1`, `r = 0` is the cost matrix). The last column moves the threshold to the one that fits those costs, `(r + g) / (5 + g)`:

| g | r | Model at 1/6 | Review everyone | Approve everyone | Model at the matching threshold |
|---|---|---|---|---|---|
| 0 | 0.5 | 0.516 | 0.500 | 1.500 | 0.472 |
| 0 | 1 | 0.814 | 1.000 | 1.500 | 0.828 |
| 1 | 0 | 0.557 | 0.700 | 1.500 | 0.557 |
| 1 | 1 | 1.153 | 1.700 | 1.500 | 1.101 |

At the frozen threshold of 1/6 the model beats reviewing everyone if `0.36 * g + 0.40 * r > 0.22`. With `g = 0` that means `r > 0.54`. This limit belongs to that threshold: at `r = 0.5` a threshold of 0.10 costs 0.472 and does beat it.

The same decisions at other shares of bad applicants. "Corrected" adjusts the probabilities to that share, which the service does not do.

| Bad | Model at 1/6 | Corrected | Review everyone | Approve everyone |
|---|---|---|---|---|
| 30% | 0.557 | 0.557 | 0.700 | 1.500 |
| 10% | 0.509 | 0.399 | 0.900 | 0.500 |
| 5% | 0.497 | 0.236 | 0.950 | 0.250 |
| 2% | 0.490 | 0.104 | 0.980 | 0.100 |

Below about 10% the released threshold is worse than approving everyone. At 2% even the correction does not help.

## What the 14 other answers buy (`make audit`)

Account status, duration and credit history alone make a model too. Here all four versions may send the same 116 of 200 applicants to review, over 50 overlapping random splits:

| Version | Cost | Bad approved of 200 | Good approved, under 26 divided by the others |
|---|---|---|---|
| 17 answers, penalty 0.3 (released) | 0.588 | 10.3 | 0.897 |
| 17 answers, no penalty | 0.575 | 9.8 | 0.782 |
| 3 answers, penalty 0.3 | 0.571 | 9.7 | 0.754 |
| 3 answers, no penalty | 0.586 | 10.2 | 0.693 |

With equal work the released version costs the most of the four, and its gap by age is the smallest. That smaller gap is the reason for the other 14 answers, and not a lower cost. The three answers were picked after the data had been seen, and the number of reviews comes from the fixed split, so this table explains and does not choose.

## What each answer adds (`make audit`)

Ten of the 17 answers can be left out, one at a time, without a higher cost. No single one changes it by more than 0.030.

Account status, duration and credit history alone cost 0.566, but the ratio by age among good applicants falls from 0.715 (0.718 above, by a fit with another tolerance) to 0.590. They were picked after seeing the data: optimistic. [All 17 answers](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.1.0/RESULTS.md#what-each-answer-adds-make-audit).

## Protected attributes (`make audit`)

Without them, cross-validated ROC AUC falls from 0.776 to 0.770 (sd 0.028), and with the penalty to 0.762 (sd 0.027).

The ratio by age depends on the sample: on all 1,000 applicants it is 0.852, and 0.925 among good ones.

## Drift

PSI measures change from the training data. For 400 applicants from the same dataset the highest was 0.020 (exit code 0). With amounts x1.8 and durations +12 months it was 2.368 (exit code 1). Most of the first sample is training data, so it only shows that the check stays quiet. [How to run it](docs/runbook.md#check-for-drift).

## Not run

- A roll back of the deployed image, until the step in CI has passed ([runbook](docs/runbook.md#roll-back)).
- A remote MLflow server.
- A cloud or multi-node cluster.
- Automatic retraining.
