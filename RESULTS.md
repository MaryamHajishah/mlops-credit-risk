# Results

Measured on 24 and 25 December 2026 on a laptop and in a cloud sandbox. CI compares the tables marked `make pipeline` with its own run ([check_results.py](scripts/check_results.py)). The rest was measured by hand, and figures marked "earlier" with a report that is no longer in the code. Its tables are at [commit 3dadbff](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/RESULTS.md).

1,000 applicants, 30% bad, 200 held out (seed 42). Bad credits are oversampled, so no figure describes real applicants. Costs are per applicant: 5 for approving a bad one, 1 for reviewing a good one. A review of a bad applicant counts as free.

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

The simplest within one standard error of the best is chosen.

## Penalty choice (`make pipeline`)

On the same folds. The ratios are the lower approval rate of the two age groups divided by the higher.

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

On them the penalty makes decisions more expensive: 0.670 against 0.570 without it. Over 50 random splits the average difference was 0.014 (earlier).

## Saving over no model (`make pipeline`)

Against reviewing everyone, with a 95% interval. The last column is the share of 5,000 resamples of the applicants in which the model costs less. The gate needs 0.90 on the training rows.

| Rows | Saving | Low | High | Resamples with a saving |
|---|---|---|---|---|
| Training rows, out of fold | 0.143 | 0.064 | 0.217 | >0.99 |
| Held-out rows | 0.030 | -0.175 | 0.215 | 0.62 |

The share is not the probability that the saving is real. The training rows also chose the model and the penalty, so their figure flatters it. With the whole selection repeated in outer folds, the saving was 0.121 (0.038 to 0.200, earlier). The held-out rows alone do not show that the model beats no model.

## Cost by threshold

Out-of-fold decisions for all 1,000 applicants, so the figures differ from those of the 200 held-out ones. `python -m credit_risk.audit --images docs/img` draws the chart.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.svg">
  <img alt="Cost per applicant by decision threshold. The usual 0.50 costs more than reviewing everyone, the threshold taken from the costs less." src="docs/img/cost-light.svg" width="640">
</picture>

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

Without the penalty, good applicants under 26 are approved at 0.400 and bad ones at 0.119. So with it more young applicants who repay get a credit, and more young ones who do not. The 95% interval of the 0.807 was 0.61 to 1.01 (earlier), so the target of 0.80 is not shown to be met.

## Calibration by group (`make pipeline`)

A warning means more than 1.96 standard errors between observed and predicted risk.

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

## Drift

PSI measures change from the training data. For 400 applicants from the same dataset the highest was 0.020 (exit code 0). With amounts x1.8 and durations +12 months it was 2.368 (exit code 1). Most of the first sample is training data, so it only shows that the check stays quiet. [How to run it](docs/runbook.md#check-for-drift).

## Roll back

CI rolled out the released image on a local Kubernetes cluster (kind), replaced it with another one and went back. After each step both replicas had the right image and model. This passed on `main` on 25 December 2026 ([run 51845653645](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51845653645), job `image`). [How to do it](docs/runbook.md#roll-back).

## Not run

- A remote MLflow server.
- A cloud or multi-node cluster.
- Automatic retraining.
