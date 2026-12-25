# Model card: credit-risk-sgc

| | |
|---|---|
| Model | Logistic regression (scikit-learn), trained with a penalty of 0.3 on the approval gap by age |
| Output | Probability of a bad credit, a decision (`approve` or `review`), and up to 3 reasons |
| Decision threshold | 1/6, from the costs in the dataset: 5 for approving a bad applicant, 1 for reviewing a good one |
| Data | South German Credit, 1,000 applicants, 30% bad (oversampled). See the [datasheet](docs/datasheet.md) |
| Inputs | 17 answers. Personal status (which includes sex), age and foreign-worker status are never inputs. Age is used in training only |
| Format | skops, loaded with an allow-list of types kept in the code |

## Intended use

A worked example of how to train, check, release, serve and monitor a model. It is not fit for real lending decisions: the data has 1,000 rows and is from Germany, 1973 to 1975.

Bad credits are heavily oversampled. The predicted probabilities do not describe real applicants, and the threshold of 1/6 is right only for a population like this sample.

**When it is not worth using.** The costs count a review of a bad applicant as free, by a reviewer who never errs. If a review costs only staff time, the model beats reviewing everyone only when that time costs more than 0.54, or 11% of the loss from one bad loan. With 5% bad loans, a realistic share, it would be worse than approving everyone: 0.50 per applicant against 0.25 ([both tables](RESULTS.md#when-the-model-is-worth-using-make-audit)).

## Performance

On 200 held-out applicants: ROC AUC 0.736, Brier skill 0.148 (0 is the base rate, 1 is perfect) and a cost of 0.670 per applicant. Reviewing everyone costs 0.700. That saving alone is weak evidence, with a confidence of 0.62. On the training rows, out of fold, the saving is 0.143 (95% interval 0.064 to 0.217) with a confidence above 0.99. Those rows also chose the model, so the figure is slightly optimistic.

With 200 rows the uncertainty is large. The cross-validated ROC AUC is 0.762 (sd 0.027). Gradient boosting ranks applicants better in 39 of 50 random splits, but its cost is within one standard error, so the simpler model was chosen. [All results](RESULTS.md).

## Fairness

**What is done.** Good applicants should be approved at the same rate in both age groups. Five strengths of a penalty on that gap are compared on the training rows. Of those with about the lowest cost, the smallest that measures a ratio of 0.80 is used ([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)). The 0.80 comes from US employment guidance. Here it is a target and a warning level, not a legal limit.

**What remains.** Every run publishes these as warnings, and none of them blocks a release ([figures by group](RESULTS.md#approval-and-calibration-by-group-make-pipeline)):

| Group | Finding |
|---|---|
| Under 26, all applicants | approved at 0.750 of the rate of the others |
| "Female: single", good applicants | approved at 0.794 of the highest rate, down from 0.856 without the penalty. Only 58 people |
| Under 26 | risk underestimated, 0.342 predicted and 0.432 observed: more people get a credit they may not repay |
| "Female: non-single or male: single" | risk underestimated, 0.293 and 0.366: the same |
| "Male: married/widowed" | risk overestimated, 0.313 and 0.262: more good applicants wait for a review |

Good applicants under 26 are approved at 0.807 of the rate of the others. The 95% interval is 0.61 to 1.01, without refitting the model, and rests on 83 people. So the target is not shown to be met.

**The price is calibration.** Without the penalty the model predicts 0.380 for applicants under 26, closer to the 0.432 observed. Equal opportunity and calibration cannot both hold when the bad rates of the groups differ.

The calibration test flags about one well calibrated group in twenty by chance, and the groups overlap. It is a screen, not proof ([record 0024](docs/decisions/0024-warn-about-calibration-by-group.md)).

## Limitations

- **It would not replace a model without the penalty.** Against that model its confidence is 0.01, and 0.90 is needed: on the held-out rows it costs 0.670 against 0.570. Over 50 random splits the average difference is 0.014. It was released before CI compared a new model with the released one ([record 0026](docs/decisions/0026-restore-the-champion-from-the-released-image.md)).
- **A model trained by hand** with `--model` skips the search for a fairer version. It could be cheaper and replace the champion in a local registry. CI does not use that option.
- **The held-out rows are not fresh evidence.** Earlier versions scored all candidates on them, and every release uses them again.
- **Old, small data.** Amounts are in Deutsche Mark, after a transformation that is not documented.
- **Calibration** is checked coarsely, by the Brier score and by group. The threshold assumes calibrated probabilities, and for three of the six judged groups they do not fit.
- **No outcomes after release.** The drift report sees inputs and scores. It cannot see whether the model still predicts defaults correctly.
- **Reasons** treat answers as independent and leave out interactions. A reason is not a cause: here, applicants with real estate have the highest bad rate of the property groups (44%).
- **Small groups are not judged.** With 31 foreign workers in the training rows, a gap there would go unseen.
- **Sex cannot be audited.** The data cannot tell the sexes apart, so a difference would go unseen ([record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).
- **Proxies.** Leaving out protected attributes does not remove what correlates with them.
- **Age in training** is a legal question that a real lender would have to settle first.

## Regulation

This is an engineering map and not legal advice. Nothing here has been assessed for conformity.

**AI Act** (Regulation (EU) 2024/1689). Assessing the creditworthiness of people is high-risk
under Annex III, point 5(b). The obligations apply from 2 December 2027, moved from 2 August 2026 by the Digital Omnibus on AI.

| Article | What the code does | What is missing |
|---|---|---|
| 9 Risk management | the checks before a release, a search for a fairer model, warnings | a written risk register and misuse analysis |
| 10 Data governance | data contract and fingerprint, a [datasheet](docs/datasheet.md), an audit by group | data that represents today's applicants |
| 11 Technical documentation | the documents, and every run logged in MLflow | the Annex IV structure |
| 12 Record-keeping | with `PREDICTION_LOG`, every request with its model, score, decision and reasons | retention rules, tamper-proof storage |
| 13 Information for deployers | this card | instructions for use written for a lender |
| 14 Human oversight | a risky applicant goes to a person, with the reasons | the review workflow itself |
| 15 Accuracy, robustness, security | the checks before a release, input validation, a drift report, a signed image, an [assessment of the API](docs/api-security.md) | adversarial testing, authentication on the API |
| 27 Fundamental rights impact assessment | the audit by group is one input | the assessment, which is the deployer's |
| 17, 43, 49, 72, 73 | | quality management, conformity assessment, EU database registration, post-market monitoring plan, incident reporting |

**Consumer Credit Directive** (Directive (EU) 2023/2225), applying from 20 November 2026.

| Article | What the code does | What is missing |
|---|---|---|
| 18(8) Automated assessment: right to human intervention, a clear explanation, to give one's view and ask for a review | `review` sends the case to a person, who starts from the reasons | the explanation to the applicant and the appeal process |
| 18(3) No special categories of personal data (GDPR Art. 9) | none among the inputs | |
| 6 Non-discrimination on the grounds in Art. 21 of the Charter, including nationality, sex and age | none of these is an input, and approval rates are audited by group | proxies remain, a gap by age remains, and sex and foreign workers cannot be judged ([Fairness](#fairness)). Whether a lender may use age in training is a legal question |

The AI Act's own right to an explanation (Art. 86) applies only where no other EU law gives one. Here Art. 18(8) does.

**GDPR Art. 22.** In SCHUFA (C-634/21, 7 December 2023) the Court of Justice held that a credit score can
itself be an automated decision when a lender relies on it heavily. Here the model alone approves, but
never refuses.
