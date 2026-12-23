# Model card: credit-risk-sgc

| | |
|---|---|
| Model | Logistic regression in a scikit-learn pipeline (scaling, one-hot encoding) |
| Output | Probability that an applicant is a bad credit risk, a decision (`approve` or `review`), and up to 3 reasons |
| Decision threshold | 1/6, from the dataset's cost matrix (approving a bad applicant costs 5, reviewing a good one costs 1) |
| Data | South German Credit, [UCI dataset 522](https://archive.ics.uci.edu/dataset/522/south+german+credit), 1,000 applicants, 30% bad (oversampled). See the [datasheet](docs/datasheet.md) |
| Inputs | 17 attributes. Personal status (which includes sex), age and foreign-worker status are excluded |
| Format | skops, loaded with an allow-list of types kept in the code |
| Licence | MIT for the code, CC BY 4.0 for the dataset |

## Intended use

A worked example of how to train, gate, promote, serve and monitor a credit model. It is not fit for
real lending decisions: the data has 1,000 rows and is from Germany, 1973 to 1975.

Bad credits are heavily oversampled in the data. The 30% base rate and the predicted probabilities do not
describe real applicants, and the 1/6 threshold is right only for a population like this sample.

In the EU, a system like this is regulated as a high-risk AI system and as part of a consumer credit
process. [Regulation](#regulation) maps what the code does against those rules, and what it leaves out.

## Performance

Measured on 200 held-out applicants (stratified 20% split, seed 42). `RESULTS.md` has the commands.

| | Logistic regression | Gradient boosting | Baseline |
|---|---|---|---|
| ROC AUC | 0.746 | 0.786 | 0.500 |
| Brier skill (0 is the base rate, 1 is perfect) | 0.150 | 0.253 | 0.000 |
| Cost per applicant | 0.570 | 0.655 | 0.700 |

Reviewing every applicant without a model costs 0.700.

With 200 rows the uncertainty is large. Over 5x5 cross-validation the ROC AUC of the logistic regression is
0.770 (sd 0.028). Gradient boosting ranks applicants better, also in 39 of 50 random splits, but its decisions
at the 1/6 threshold cost more on the held-out rows. Cost decides a release, so it was refused promotion
(bootstrap confidence 0.14, 0.90 needed).

## Fairness

The three protected attributes are never model inputs. They stay in the dataset so the decisions can be
audited by group, and every training run logs that audit as `fairness_audit.json`.

Sex cannot be recovered from this data: one code of personal status covers non-single women and single men.
The audit therefore uses the four published codes and derives no figure by sex
([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).

Measured with `make audit` on out-of-fold predictions for all 1,000 applicants, at the 1/6 threshold, with
the released inputs:

| Group | Size | Bad rate | Approval rate | Ratio to the highest rate |
|---|---|---|---|---|
| Age 26 and over | 810 | 0.272 | 0.436 | 1.000 |
| Age under 26 | 190 | 0.421 | 0.289 | 0.664 |
| Foreign worker: no | 963 | 0.307 | 0.407 | 0.941 |
| Foreign worker: yes (too small to judge) | 37 | 0.108 | 0.432 | 1.000 |
| Personal status: female: non-single or male: single | 310 | 0.352 | 0.413 | 1.000 |
| Personal status: female: single | 92 | 0.272 | 0.391 | 0.948 |
| Personal status: male: divorced/separated | 50 | 0.400 | 0.360 | 0.872 |
| Personal status: male: married/widowed | 548 | 0.266 | 0.412 | 0.999 |

Leaving the attributes out costs 0.006 cross-validated ROC AUC (0.776 to 0.770), well inside the noise. The
gap by age narrows from a ratio of 0.61 to 0.66 but stays below 0.80, the ratio often used as a warning level.
More of the younger applicants have a bad outcome in this data, and the model picks that up through other
answers. The gap is reported and does not block a release. There is no policy yet on what gap is acceptable.

## Limitations

- **Hold-out reuse.** Every candidate is judged on the same 200 rows. After many candidates the champion
  will be partly fitted to them.
- **Old, small data.** Amounts are in Deutsche Mark and went through a transformation that is not documented.
- **Calibration** is checked through the Brier score only, which is coarse at this sample size. The oversampling also means
  that the probabilities hold only for a population with the same base rate.
- **No labels after release.** Drift detection watches inputs and scores. It cannot see whether the
  model still predicts defaults correctly until repayment outcomes arrive.
- **Reasons** compare with a typical applicant. The most common checking-account answer (200 DM or more, or
  salary for at least 1 year) also has the lowest bad rate, so any other account status can be a reason.
- **Sex cannot be audited.** The data cannot tell the sexes apart, so a difference would go unseen.
- **Proxies.** Removing protected attributes does not remove what correlates with them.

## Regulation

An engineering map, not legal advice. It shows which requirements the code supports and which it
leaves to the lender. Nothing here has been assessed for conformity.

**AI Act** (Regulation (EU) 2024/1689). Evaluating the creditworthiness of natural persons is high-risk
under Annex III, point 5(b). The Digital Omnibus on AI moved the date these obligations apply from
2 August 2026 to 2 December 2027.

| Article | What the code does | What is missing |
|---|---|---|
| 9 Risk management | gates on skill and cost, promotion only with bootstrap evidence, a registry error never promotes | a written risk register and misuse analysis |
| 10 Data governance | data contract, SHA-256 of the data, a [datasheet](docs/datasheet.md) with the codebook, protected attributes kept out of the model and audited by the groups the data records | data that represents today's applicants |
| 11 Technical documentation | README, this card, `RESULTS.md`, every MLflow run with parameters, data hash and metrics | the Annex IV structure |
| 12 Record-keeping | with `PREDICTION_LOG`: time, request id, model version, inputs, score, decision and reasons for every request | retention rules, tamper-proof storage |
| 13 Information for deployers | this card: intended use, performance, threshold, limits | instructions for use written for a lender |
| 14 Human oversight | the model never refuses anyone on its own: a risky applicant goes to `review`, with the reasons | the review workflow itself |
| 15 Accuracy, robustness, security | gates, drift monitoring, typed input validation, skops instead of pickle, signed build provenance, vulnerability scan | adversarial testing, authentication on the API |
| 27 Fundamental rights impact assessment | the fairness audit is one input to it | the assessment, which is the deployer's |
| 17, 43, 49, 72, 73 | | quality management, conformity assessment, EU database registration, post-market monitoring plan, incident reporting: organisational, not code |

**Consumer Credit Directive** (Directive (EU) 2023/2225), applying from 20 November 2026.

| Article | What the code does | What is missing |
|---|---|---|
| 18(8) Automated assessment: right to human intervention, a clear explanation, to give one's view and ask for a review | `review` sends the case to a person; the reasons are what the explanation starts from | the explanation to the applicant and the appeal process, which are the lender's |
| 18(3) No special categories of personal data (GDPR Art. 9) | none among the inputs | |
| 6 Non-discrimination on the grounds in Art. 21 of the Charter, including nationality, sex and age | personal status (which includes sex), age and foreign-worker status are not inputs; approval rates are audited by the groups the data records | proxies remain. Differences by sex cannot be measured, and the foreign-worker group is too small to judge. The age ratio of 0.66 is reported but does not block a release, and it is the clearest open issue |

The AI Act's own right to an explanation (Art. 86) applies only where no other EU law gives one, so for
consumer credit, Art. 18(8) of the Directive is the rule that applies.

**GDPR Art. 22.** In SCHUFA (C-634/21, 7 December 2023) the Court of Justice held that a credit score can
itself be an automated decision when a lender relies on it heavily. Here the model alone approves, but
never refuses: every applicant above the threshold is decided by a person.
