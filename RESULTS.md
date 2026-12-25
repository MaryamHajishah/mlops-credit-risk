# Results

Measured on 24 and 25 December 2026 on a laptop. CI compares the tables marked `make pipeline` with its own run. The rest was measured by hand.

1,000 applicants, 30% bad, 200 held out (seed 42). Bad credits are oversampled, so no figure describes real applicants. Costs are per applicant: 5 for approving a bad one, 1 for reviewing a good one.

Earlier data: [tag v1.0.0](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.0.0/RESULTS.md#old-and-new-data). Longer `make audit` tables: [tag v1.1.0](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.1.0/RESULTS.md#when-the-model-is-worth-using-make-audit).

## Model choice (`make pipeline`)

5-fold cross-validation, repeated 10 times, on the 800 training rows:

| Candidate | Cost | Difference | Standard error | Chosen |
|---|---|---|---|---|
| Baseline (base rate) | 0.700 | 0.152 | 0.038 | |
| Logistic regression | 0.558 | 0.010 | 0.022 | yes |
| Gradient boosting | 0.548 | 0.000 | 0.000 | |

The simplest within one standard error of the best is chosen ([record 0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md)).

## Penalty choice (`make pipeline`)

On the same folds. The ratios compare approval under 26 with the others ([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)).

| Penalty | Cost | Difference | Standard error | ROC AUC | Ratio | Ratio if good | Chosen |
|---|---|---|---|---|---|---|---|
| 0 | 0.558 | 0.003 | 0.010 | 0.778 | 0.617 | 0.718 |  |
| 0.03 | 0.555 | 0.001 | 0.007 | 0.776 | 0.656 | 0.750 |  |
| 0.1 | 0.555 | 0.000 | 0.000 | 0.772 | 0.712 | 0.790 |  |
| 0.3 | 0.557 | 0.002 | 0.005 | 0.767 | 0.750 | 0.807 | yes |
| 1 | 0.568 | 0.013 | 0.008 | 0.764 | 0.773 | 0.818 |  |

0.3 is the smallest penalty that measures 0.80 or more at about the lowest cost. Its ratio of 0.807 has a 95% interval of 0.61 to 1.01 and reaches 0.80 in 53% of the resamples, so the target is not shown to be met. The bootstrap does not refit the model, so the real uncertainty is larger.

## Release (`make pipeline`)

| Model | ROC AUC | Brier skill | Cost | Outcome |
|---|---|---|---|---|
| Logistic regression, penalty 0.3 | 0.736 | 0.148 | 0.670 | registered: does not beat champion v1: saves +0.000 per applicant, confidence 0.00 (needs 0.90) |

In CI the champion is the released model, trained here again, so a refusal is expected. A first local run has no champion.

On these rows the penalty makes decisions more expensive: 0.670 against 0.570 without it. Over 50 random splits it costs 0.014 more on average (sd 0.040), and only this split reaches 0.10. The released model would not replace a champion without the penalty (confidence 0.01). It was published before CI made this comparison.

These rows are not fresh evidence: earlier versions scored all candidates on them.

## Evidence for the cost gate (`make pipeline`)

The saving against reviewing everyone, with a 95% interval. The training rows need 0.90.

| Rows | Saving | Low | High | Confidence |
|---|---|---|---|---|
| Training rows, out of fold | 0.143 | 0.064 | 0.217 | 1.00 |
| Held-out rows | 0.030 | -0.175 | 0.215 | 0.62 |

The training rows also chose the model, so their figure is slightly optimistic, and it was known when the gate was added. The held-out rows alone do not show that the model beats no model. For an 80% chance of promotion a new model must truly save 0.11 to 0.17 on so few rows, so smaller improvements will often be refused.

## Approval and calibration by group (`make pipeline`)

Out-of-fold decisions on the training rows. Each ratio is to the highest rate of the attribute. Groups under 50 are not judged.

| Group | Size | Approval rate | Ratio | Good applicants | Approval rate | Ratio | Predicted | Observed |
|---|---|---|---|---|---|---|---|---|
| Age 26 and over | 654 | 0.423 | 1.000 | 477 | 0.530 | 1.000 | 0.291 | 0.271 |
| Age under 26 | 146 | 0.317 | 0.750 | 83 | 0.428 | 0.807 | 0.342 | 0.432 |
| Foreign worker: no | 769 | 0.401 | 1.000 | 532 | 0.515 | 1.000 | 0.302 | 0.308 |
| Foreign worker: yes | 31 | 0.474 | too small | 28 | 0.500 | too small | 0.259 | 0.097 |
| Personal status: female: non-single or male: single | 246 | 0.419 | 1.000 | 156 | 0.573 | 1.000 | 0.293 | 0.366 |
| Personal status: female: single | 77 | 0.412 | 0.982 | 58 | 0.455 | 0.794 | 0.240 | 0.247 |
| Personal status: male: divorced/separated | 42 | 0.326 | too small | 25 | 0.512 | too small | 0.323 | 0.405 |
| Personal status: male: married/widowed | 435 | 0.401 | 0.957 | 321 | 0.497 | 0.868 | 0.313 | 0.262 |

Two ratios below 0.80 give a warning: under 26 (0.750), and "female: single" among good applicants (0.794 on 58 people, 0.856 without the penalty).

## Calibration warnings (`make pipeline`)

A warning means more than 1.96 standard errors between observed and predicted risk ([record 0024](docs/decisions/0024-warn-about-calibration-by-group.md)).

| Group | Size | Predicted | Observed | Standard errors | Warning |
|---|---|---|---|---|---|
| Age 26 and over | 654 | 0.291 | 0.271 | -1.14 | |
| Age under 26 | 146 | 0.342 | 0.432 | 2.27 | yes |
| Foreign worker: no | 769 | 0.302 | 0.308 | 0.38 | |
| Foreign worker: yes | 31 | 0.259 | 0.097 | too small | |
| Personal status: female: non-single or male: single | 246 | 0.293 | 0.366 | 2.51 | yes |
| Personal status: female: single | 77 | 0.240 | 0.247 | 0.14 | |
| Personal status: male: divorced/separated | 42 | 0.323 | 0.405 | too small | |
| Personal status: male: married/widowed | 435 | 0.313 | 0.262 | -2.28 | yes |

About one well calibrated group in twenty is flagged by chance. The groups overlap, and the test treats applicants as independent and predictions as given. It is a screen, not proof.

## Reasons

The example applicant gets 0.0818 and `approve`. Its reasons are account status (0.0262), number of credits (0.0242) and property (0.0105).

The median response took 13.5 to 14.0 ms on a busy laptop (12.8 to 13.1 ms with the earlier method).

## Decision policies (`make audit`)

On the held-out rows, approving everyone costs 1.500 and reviewing everyone 0.700. The released model costs 0.670 at 1/6 (13 of 60 bad applicants approved) and 0.900 at 0.50 (33 of 60).

Over 50 random splits the mean cost is 0.588 at 1/6 and 0.941 at 0.50. 1/6 beat 0.50 in all 50 and reviewing everyone in 48. The splits overlap, so this is not a significance test.

## When the model is worth using (`make audit`)

The costs assume that a review of a bad applicant is free and that the reviewer never errs ([record 0027](docs/decisions/0027-say-what-a-review-is-assumed-to-cost.md)). Here a review costs `r` in staff time, and `g` more for a good applicant (`g = 1`, `r = 0` is the cost matrix):

| g | r | Released model | Review everyone | Approve everyone |
|---|---|---|---|---|
| 0 | 0.5 | 0.516 | 0.500 | 1.500 |
| 0 | 1 | 0.814 | 1.000 | 1.500 |
| 1 | 0 | 0.557 | 0.700 | 1.500 |
| 1 | 1 | 1.153 | 1.700 | 1.500 |

The model beats reviewing everyone if `0.36 * g + 0.40 * r > 0.22`. With `g = 0` that means `r > 0.54`, or 11% of the loss from one bad loan. Below that it is not worth using.

The same decisions at other shares of bad applicants. "Corrected" adjusts the probabilities to that share, which the service does not do.

| Bad | Released model | Corrected | Review everyone | Approve everyone |
|---|---|---|---|---|
| 30% | 0.557 | 0.557 | 0.700 | 1.500 |
| 10% | 0.509 | 0.399 | 0.900 | 0.500 |
| 5% | 0.497 | 0.236 | 0.950 | 0.250 |
| 2% | 0.490 | 0.104 | 0.980 | 0.100 |

Below about 10% the released threshold is worse than approving everyone. At 2% even the correction does not help.

## What each answer adds (`make audit`)

Ten of the 17 answers can be left out, one at a time, without a higher cost. No single one changes it by more than 0.030.

Account status, duration and credit history alone cost 0.566, but the ratio by age among good applicants falls from 0.715 (0.718 above, by a fit with another tolerance) to 0.590. They were picked after seeing the data: optimistic. [All 17 answers](https://github.com/MaryamHajishah/mlops-credit-risk/blob/v1.1.0/RESULTS.md#what-each-answer-adds-make-audit).

## Protected attributes (`make audit`)

Without them, cross-validated ROC AUC falls from 0.776 to 0.770 (sd 0.028), and with the penalty to 0.762 (sd 0.027).

The ratio by age depends on the sample: on all 1,000 applicants it is 0.852, and 0.925 among good ones.

## Drift

PSI measures change from the training data. For 400 applicants from the same dataset the highest was 0.020 (exit code 0). With amounts x1.8 and durations +12 months it was 2.368 (exit code 1). Most of the first sample is training data, so it only shows that the check stays quiet. [How to run it](CONTRIBUTING.md#check-for-drift).

## Not run

- A remote MLflow server.
- A cloud or multi-node cluster.
- Automatic retraining.
