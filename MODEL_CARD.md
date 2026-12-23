# Model card: credit-risk

| | |
|---|---|
| Model | Logistic regression in a scikit-learn pipeline (scaling, one-hot encoding) |
| Output | Probability that an applicant is a bad credit risk, a decision (`approve` or `review`), and up to 3 reasons |
| Decision threshold | 1/6, from the dataset's cost matrix (approving a bad applicant costs 5, reviewing a good one costs 1) |
| Data | German Credit (Statlog), OpenML `credit-g` version 1, 1,000 applicants, 30% bad |
| Inputs | 17 attributes. Sex and marital status, age, and foreign-worker status are excluded |
| Format | skops, loaded with an allow-list of types kept in the code |
| Licence | MIT for the code. See OpenML for the dataset |

## Intended use

A worked example of how to train, gate, promote, serve and monitor a credit model. It is not fit for
real lending decisions: the data is from Germany, 1973 to 1975 and has 1,000 rows.

In the EU, a system like this is regulated as a high-risk AI system and as part of a consumer credit
process. [Regulation](#regulation) maps what the code does against those rules, and what it leaves out.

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

**The figures by sex below are not valid.** The dataset cannot tell the sexes apart, see
[decision record 0006](docs/decisions/0006-exclude-and-audit-protected-attributes.md).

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

## Regulation

An engineering map, not legal advice. It shows which requirements the code supports and which it
leaves to the lender. Nothing here has been assessed for conformity.

**AI Act** (Regulation (EU) 2024/1689). Evaluating the creditworthiness of natural persons is high-risk
under Annex III, point 5(b). The Digital Omnibus on AI moved the date these obligations apply from
2 August 2026 to 2 December 2027.

| Article | What the code does | What is missing |
|---|---|---|
| 9 Risk management | gates on skill and cost, promotion only with bootstrap evidence, a registry error never promotes | a written risk register and misuse analysis |
| 10 Data governance | data contract, SHA-256 of the data, protected attributes kept out of the model and audited by group | data that represents today's applicants |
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
| 6 Non-discrimination on the grounds in Art. 21 of the Charter, including nationality, sex and age | sex and marital status, age, and foreign-worker status are not inputs; approval rates are audited by all three | proxies remain. The age ratio of 0.66 is reported but does not block a release, and it is the clearest open issue |

The AI Act's own right to an explanation (Art. 86) applies only where no other EU law gives one, so for
consumer credit, Art. 18(8) of the Directive is the rule that applies.

**GDPR Art. 22.** In SCHUFA (C-634/21, 7 December 2023) the Court of Justice held that a credit score can
itself be an automated decision when a lender relies on it heavily. Here the model alone approves, but
never refuses: every applicant above the threshold is decided by a person.
