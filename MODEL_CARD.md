# Model card: credit-risk

| | |
|---|---|
| Model | Logistic regression in a scikit-learn pipeline (scaling, one-hot encoding) |
| Output | Probability that an applicant is a bad credit risk, and a decision: `approve` or `review` |
| Decision threshold | 1/6, from the dataset's cost matrix (approving a bad applicant costs 5, reviewing a good one costs 1) |
| Data | German Credit (Statlog), OpenML `credit-g` version 1, 1,000 applicants, 30% bad |
| Inputs | 17 attributes. Sex and marital status, age, and foreign-worker status are excluded |
| Format | skops, loaded with an allow-list of types kept in the code |
| Licence | MIT for the code. See OpenML for the dataset |

## Intended use

A worked example of how to train, gate, promote, serve and monitor a credit model. It is not fit for
real lending decisions: the data is from Germany in the early 1990s and has 1,000 rows.

In the EU, systems that evaluate the creditworthiness of natural persons are listed as high-risk in
Annex III of the AI Act (Regulation (EU) 2024/1689). This project borrows some of the practices the Act
asks for (documented data, logged decisions, a human in the loop through `review`, monitoring after
release). It has not been assessed for conformity.

## Performance

Measured on 200 held-out applicants (stratified 20% split, seed 42). `RESULTS.md` has the commands.

| | Logistic regression | Gradient boosting | Baseline |
|---|---|---|---|
| ROC AUC | 0.799 | 0.786 | 0.500 |
| Brier skill (0 is the base rate, 1 is perfect) | 0.254 | 0.243 | 0.000 |
| Cost per applicant | 0.575 | 0.595 | 0.700 |

Reviewing every applicant without a model costs 0.700.

With 200 rows the uncertainty is large. The gap between the two real models is well inside the noise,
which is why gradient boosting was refused promotion (bootstrap confidence 0.37, 0.90 needed).

## Fairness

The three protected attributes are never model inputs. They stay in the dataset so the decisions can be
audited by group, and every training run logs that audit as `fairness_audit.json`.

Measured with `make audit` on out-of-fold predictions for all 1,000 applicants, at the 1/6 threshold:

| | All 20 columns | Without protected attributes |
|---|---|---|
| ROC AUC, 5x5 cross-validation | 0.786 (sd 0.026) | 0.782 (sd 0.025) |
| Approval rate, female / male | 0.355 / 0.448 | 0.403 / 0.400 |
| Sex ratio, lower / higher | 0.79 | 0.99 |
| Approval rate, under 26 / 26 and over | 0.253 / 0.458 | 0.284 / 0.428 |
| Age ratio, lower / higher | 0.55 | 0.66 |

Leaving the attributes out costs about 0.004 ROC AUC, well inside the noise, and closes the gap between
men and women. The gap by age narrows but stays below 0.80, the ratio often used as a warning level:
younger applicants have less of what the model looks at, and more of them defaulted in this data. This is
reported and does not block a release, because with 1,000 rows the ratio itself is uncertain.

## Limitations

- **Hold-out reuse.** Every candidate is judged on the same 200 rows. After many candidates the champion
  will be partly fitted to them.
- **Old, small data.** Amounts are in Deutsche Mark, and published work has found coding errors in this
  copy of the dataset.
- **Calibration** is checked through the Brier score only, which is coarse at this sample size.
- **No labels after release.** Drift detection watches inputs and scores. It cannot see whether the
  model still predicts defaults correctly until repayment outcomes arrive.
- **Proxies.** Removing protected attributes does not remove what correlates with them.
