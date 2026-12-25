# Model card: credit-risk-sgc

| | |
|---|---|
| Model | Logistic regression in a scikit-learn pipeline (scaling, one-hot encoding), trained with a penalty of 0.3 on the approval gap by age |
| Output | Probability that an applicant is a bad credit risk, a decision (`approve` or `review`), and up to 3 reasons |
| Decision threshold | 1/6, from the dataset's cost matrix (approving a bad applicant costs 5, reviewing a good one costs 1) |
| Data | South German Credit, [UCI dataset 522](https://archive.ics.uci.edu/dataset/522/south+german+credit), 1,000 applicants, 30% bad (oversampled). See the [datasheet](docs/datasheet.md) |
| Inputs | 17 attributes. Personal status (which includes sex), age and foreign-worker status are excluded. Age is used in training only |
| Format | skops, loaded with an allow-list of types kept in the code |
| Licence | MIT for the code, CC BY 4.0 for the dataset |

## Intended use

A worked example of how to train, gate, promote, serve and monitor a credit model. It is not fit for
real lending decisions: the data has 1,000 rows and is from Germany, 1973 to 1975.

Bad credits are heavily oversampled in the data. The 30% base rate and the predicted probabilities do not
describe real applicants, and the 1/6 threshold is right only for a population like this sample.

**When it is not worth using.** The costs hide an assumption: a review of a bad applicant is counted as free, and the reviewer never errs. If a review costs only staff time, the model beats reviewing everyone only when that time costs more than 0.54, or 11% of the loss from one bad loan. At a realistic share of bad loans, such as 5%, the released threshold would be worse than approving everyone (0.50 per applicant against 0.25).
[RESULTS.md](RESULTS.md#when-the-model-is-worth-using-make-audit) has both tables.

In the EU, a system like this is regulated as a high-risk AI system and as part of a consumer credit
process. [Regulation](#regulation) maps what the code does against those rules, and what it leaves out.

## Performance

The model type is chosen by 5-fold cross-validation repeated 10 times, on the 800 training applicants only
([record 0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md)). `RESULTS.md` has the commands.

| Candidate, simplest first | Cost per applicant | Difference to the best | Standard error | Chosen |
|---|---|---|---|---|
| Baseline | 0.700 | 0.152 | 0.038 | |
| Logistic regression | 0.558 | 0.010 | 0.022 | yes |
| Gradient boosting | 0.548 | 0.000 | 0.000 | |

Gradient boosting costs a little less, but the difference is inside one standard error, so the simpler model is
chosen. It is then trained on the 800 with the penalty described under [Fairness](#fairness), and measured on 200
held-out applicants (stratified 20% split, seed 42):

| | Logistic regression |
|---|---|
| ROC AUC | 0.736 |
| Brier skill (0 is the base rate, 1 is perfect) | 0.148 |
| Cost per applicant | 0.670 |

Reviewing every applicant without a model costs 0.700, so on these rows the model passes the cost gate by 0.030. That alone is weak
evidence: a bootstrap gives it a confidence of 0.62. Out of fold on the training rows the saving is 0.143 (95% interval 0.064 to
0.217), with a confidence above 0.99, and 0.90 is needed ([record 0028](docs/decisions/0028-require-evidence-that-the-model-beats-no-model.md)).
Those rows also chose the model, so that figure is slightly optimistic.

The
same model without the penalty costs 0.570 on them. That is an unusually large difference: over 50 random splits the
penalty costs 0.014 more on average (sd 0.040), and 0.10 or more only on this split.

With 200 rows the uncertainty is large. Over 5x5 cross-validation the ROC AUC of the logistic regression is
0.762 (sd 0.027), against 0.770 (sd 0.028) without the penalty. Gradient boosting has a higher ROC AUC than the plain
logistic regression in 39 of 50 random splits.

## Fairness

The three protected attributes are never model inputs. They stay in the dataset so the decisions can be audited by
group, and every training run logs that audit as `fairness_audit.json`. Age is also used in training, for the penalty
below.

Sex cannot be recovered from this data: one code of personal status covers non-single women and single men.
The audit therefore uses the four published codes and derives no figure by sex
([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).

**Search for a fairer model** ([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)). The aim is equal opportunity: good applicants
should be approved at the same rate in both age groups. A penalty on the difference in mean log-odds between good
applicants under 26 and the others is tried at five strengths, on the training rows and the folds of the model choice:

| Penalty | Cost per applicant | Difference to the cheapest | Standard error | ROC AUC | Approval ratio by age | Ratio among good applicants | Chosen |
|---|---|---|---|---|---|---|---|
| 0 | 0.558 | 0.003 | 0.010 | 0.778 | 0.617 | 0.718 |  |
| 0.03 | 0.555 | 0.001 | 0.007 | 0.776 | 0.656 | 0.750 |  |
| 0.1 | 0.555 | 0.000 | 0.000 | 0.772 | 0.712 | 0.790 |  |
| 0.3 | 0.557 | 0.002 | 0.005 | 0.767 | 0.750 | 0.807 | yes |
| 1 | 0.568 | 0.013 | 0.008 | 0.764 | 0.773 | 0.818 |  |

Among the penalties whose cost is within one standard error of the cheapest, the smallest with a measured ratio of 0.80
or more among good applicants is used. Its ratio of 0.807 has a 95% bootstrap interval of 0.61 to 1.01, without refitting the
model, so the data does not show that the target is met. The 0.80 comes from US employment guidance (the "four-fifths rule"). Here it is a target and a
warning level, not a legal limit.

**What remains.** Out-of-fold decisions of the released model for the 800 training applicants, averaged over 10
repeats, at the 1/6 threshold. A group under 50 applicants is shown, never judged and never the reference. For the ratio
among good applicants, the 50 are good applicants.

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

Two ratios are below 0.80, and every run publishes them as warnings: applicants under 26 among all applicants (0.750),
and "female: single" among good applicants (0.794, down from 0.856 without the penalty). A warning does not block a release.

**The price is calibration.** The model predicts a mean risk of 0.342 for applicants under 26, and 0.432 of them had a bad
outcome. Without the penalty it predicts 0.380. So it underestimates the risk of younger applicants as a group. Equal
opportunity and calibration cannot both hold when the bad rates of the groups differ.

**Calibration warnings** ([record 0024](docs/decisions/0024-warn-about-calibration-by-group.md)). Each run compares the observed bad rate of every
judged group with its mean predicted risk and warns above 1.96 standard errors. Three of the six judged groups are flagged:

| Group | Predicted risk | Observed | Standard errors apart | What it means for the group |
|---|---|---|---|---|
| Age under 26 | 0.342 | 0.432 | 2.27 | risk underestimated: more applicants with a bad outcome are approved, who may get a credit they cannot repay |
| Personal status: female: non-single or male: single | 0.293 | 0.366 | 2.51 | the same |
| Personal status: male: married/widowed | 0.313 | 0.262 | -2.28 | risk overestimated: more good applicants wait for a review |

Each group is tested by itself, so about one well calibrated group in twenty is flagged by chance. The groups overlap, and the
formula treats applicants as independent, so this is a screen and no proof.

The penalty was chosen on 83 good applicants under 26, so the ratios are uncertain, as the interval above shows. Using age in training is itself a legal
question that a real lender would have to settle first.

Leaving the protected attributes out costs 0.006 cross-validated ROC AUC (0.776 to 0.770), well inside the noise, and
does not remove the gap by itself. `RESULTS.md` has the audit over all 1,000 applicants.

## Limitations

- **The penalised model would not replace an unpenalised champion.** On the held-out rows its confidence is 0.01, and 0.90
  is needed. It was released because the registry in CI was empty before version 1.1.0. CI now compares each new model with the
  released one ([record 0026](docs/decisions/0026-restore-the-champion-from-the-released-image.md)). A model trained by hand
  with `--model` skips the search for a fairer version, could be cheaper and could replace the champion in a local registry.
- **Hold-out reuse.** The 200 held-out rows judge one model per release, but earlier versions of this project scored
  all three candidates on them. They are not fresh evidence.
- **Old, small data.** Amounts are in Deutsche Mark and went through a transformation that is not documented.
- **Calibration** is checked through the Brier score, which is coarse at this sample size, and through the mean predicted
  risk by group. The 1/6 threshold assumes calibrated probabilities, and for three groups they do not fit (see [Fairness](#fairness)). The oversampling also means
  that the probabilities hold only for a population with the same base rate.
- **No labels after release.** Drift detection watches inputs and scores. It cannot see whether the
  model still predicts defaults correctly until repayment outcomes arrive.
- **Reasons** compare each answer with the average over all applicants
  ([record 0020](docs/decisions/0020-give-reasons-against-the-average-applicant.md)). They treat answers as
  independent and leave out interactions, and a reason is not a cause.
- **Small groups are not judged.** With 31 foreign workers in the training rows, a gap there would go unseen.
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
| 9 Risk management | gates on skill and cost, with evidence for the saving, a search for a fairer model, promotion only with bootstrap evidence, a registry error never promotes | a written risk register and misuse analysis |
| 10 Data governance | data contract, SHA-256 of the data, a [datasheet](docs/datasheet.md) with the codebook, protected attributes kept out of the model and audited by the groups the data records | data that represents today's applicants |
| 11 Technical documentation | README, this card, `RESULTS.md`, every MLflow run with parameters, data hash and metrics | the Annex IV structure |
| 12 Record-keeping | with `PREDICTION_LOG`: time, request id, model version and training run, inputs, score, decision and reasons for every request | retention rules, tamper-proof storage |
| 13 Information for deployers | this card: intended use, performance, threshold, limits | instructions for use written for a lender |
| 14 Human oversight | the model never refuses anyone on its own: a risky applicant goes to `review`, with the reasons | the review workflow itself |
| 15 Accuracy, robustness, security | gates, drift monitoring, typed input validation, no decision on an invalid score, skops instead of pickle, signed build provenance, vulnerability scan, an [assessment of the API](docs/api-security.md) | adversarial testing, authentication on the API |
| 27 Fundamental rights impact assessment | the fairness audit is one input to it | the assessment, which is the deployer's |
| 17, 43, 49, 72, 73 | | quality management, conformity assessment, EU database registration, post-market monitoring plan, incident reporting: organisational, not code |

**Consumer Credit Directive** (Directive (EU) 2023/2225), applying from 20 November 2026.

| Article | What the code does | What is missing |
|---|---|---|
| 18(8) Automated assessment: right to human intervention, a clear explanation, to give one's view and ask for a review | `review` sends the case to a person; the reasons are what the explanation starts from | the explanation to the applicant and the appeal process, which are the lender's |
| 18(3) No special categories of personal data (GDPR Art. 9) | none among the inputs | |
| 6 Non-discrimination on the grounds in Art. 21 of the Charter, including nationality, sex and age | personal status (which includes sex), age and foreign-worker status are not inputs; approval rates are audited by the groups the data records | proxies remain. Differences by sex cannot be measured, and the foreign-worker group is too small to judge. The approval ratio by age is 0.750, and 0.807 among good applicants (95% interval 0.61 to 1.01), after a penalty that uses age in training. Whether a lender may use it that way is a legal question |

The AI Act's own right to an explanation (Art. 86) applies only where no other EU law gives one, so for
consumer credit, Art. 18(8) of the Directive is the rule that applies.

**GDPR Art. 22.** In SCHUFA (C-634/21, 7 December 2023) the Court of Justice held that a credit score can
itself be an automated decision when a lender relies on it heavily. Here the model alone approves, but
never refuses: every applicant above the threshold is decided by a person.
