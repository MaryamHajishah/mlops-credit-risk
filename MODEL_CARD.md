# Model card: credit-risk-sgc

| | |
|---|---|
| Model | Logistic regression (scikit-learn), trained with a penalty of 0.3 on the approval gap by age |
| Output | Probability of a bad credit, a decision (`approve` or `review`), and up to 3 reasons |
| Decision threshold | 1/6, from the costs in the dataset: 5 for approving a bad applicant, 1 for reviewing a good one |
| Data | South German Credit, 1,000 applicants, 30% bad (oversampled). See the [datasheet](docs/datasheet.md) |
| Inputs | 17 answers. Personal status (which includes sex), age and foreign-worker status are never inputs. Age enters the penalty in training, and nothing else |
| Format | skops, loaded with an allow-list of types kept in the code |

## Intended use

A worked example of how to train, check, release, serve and monitor a model. It is not fit for real lending decisions: the data has 1,000 rows and is from Germany, 1973 to 1975.

Bad credits are heavily oversampled. The predicted probabilities do not describe real applicants, and the threshold of 1/6 is right only for a population like this sample.

The service recommends. It has no queue for the reviews and does not know who reviewed what.

**When it is not worth using.** The costs count a review of a bad applicant as free, by a reviewer who never errs. If a review costs only staff time, the released threshold of 1/6 beats reviewing everyone only when that time costs more than 0.54, or 11% of the loss from one bad loan. Another threshold has another limit: at a staff cost of 0.50, a threshold of 0.10 would be right, and it does beat reviewing everyone. With 5% bad loans, a realistic share, the released threshold would be worse than approving everyone: 0.50 per applicant against 0.25 ([both tables](RESULTS.md#when-the-model-is-worth-using-make-audit)).

## Performance

On 200 held-out applicants: ROC AUC 0.736, Brier skill 0.148 (0 is the base rate, 1 is perfect) and a cost of 0.670 per applicant. Reviewing everyone costs 0.700. The model is cheaper in 0.62 of the resamples of these applicants, which shows little, and earlier versions have used the same rows.

The figures from development are about the recipe, trained again, and not about the released file. Out of fold on the training rows the saving is 0.143 (95% interval 0.064 to 0.217). Those rows also chose the model and the penalty. With the whole selection repeated in outer folds the saving is 0.121 (0.038 to 0.200), and the penalty of 0.3 wins in only 2 of 15 folds. The cross-validated ROC AUC is 0.762 (sd 0.027). Gradient boosting ranks applicants better in 39 of 50 random splits, but its cost is within one standard error, so the simpler model was chosen. [All results](RESULTS.md).

## Fairness

**What is done.** The aim is that good applicants are approved at the same rate in both age groups. The penalty does not act on that rate itself: it narrows the difference in mean log-odds between the good applicants of the two groups. Five strengths are compared on the training rows. Of those with about the lowest cost, the smallest that measures a ratio of 0.80 is used ([record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md)). The 0.80 comes from US employment guidance. Here it is a target and a warning level, not a legal limit.

**What remains.** Every run publishes the gaps as warnings, and none of them blocks a release ([figures by group](RESULTS.md#decisions-by-group-make-pipeline)):

| Group | Finding |
|---|---|
| Under 26, all applicants | approved at 0.750 of the rate of the others |
| Under 26, good applicants (83 people) | 0.428 approved, 0.400 without the penalty. For the older ones 0.530 of 477, and 0.559 without it |
| Under 26, bad applicants (63 people) | 0.171 approved, 0.119 without the penalty: more people get a credit that they may not repay |
| "Female: single", good applicants | approved at 0.794 of the highest rate, down from 0.856 without the penalty. Only 58 people |
| Under 26 | risk underestimated, 0.342 predicted and 0.432 observed |
| "Female: non-single or male: single" | risk underestimated, 0.293 and 0.366: the same |
| "Male: married/widowed" | risk overestimated, 0.313 and 0.262: more good applicants wait for a review |

Good applicants under 26 are approved at 0.807 of the rate of the older ones. This ratio always has the younger group on top. The search uses the lower rate divided by the higher, which is the same number here and never goes above 1. The 95% interval is 0.61 to 1.01, without refitting the model. So the target is not shown to be met.

**What the penalty costs.** Without it the model predicts 0.380 for applicants under 26, closer to the 0.432 observed. That is an effect of this penalty and not a law: equal opportunity and calibration can hold together, also when the bad rates of the groups differ ([example](docs/decisions/0021-train-for-equal-opportunity-by-age.md)). With the same number of reviews, the penalty also costs a little more ([table](RESULTS.md#what-the-14-other-answers-buy-make-audit)).

The calibration test flags about one well calibrated group in twenty by chance, and the groups overlap. It is a screen, not proof ([record 0024](docs/decisions/0024-warn-about-calibration-by-group.md)).

## Limitations

- **It would not replace a model without the penalty.** On the held-out rows it costs 0.670 against 0.570, and is cheaper in 0.01 of the resamples, where 0.90 is needed. Over 50 random splits the average difference is 0.014. It was released before CI compared a new model with the released one ([record 0026](docs/decisions/0026-restore-the-champion-from-the-released-image.md)).
- **A model promoted by hand** with `--promote` skips the search for a fairer version. It could be cheaper and replace the champion in a local registry. CI does not use that option.
- **Its development figures are unavailable.** Version 1 was stored without its recipe. The figures here come from the same recipe trained again, whose decisions on the 200 held-out rows are the same.
- **The held-out rows are not fresh evidence.** Earlier versions scored all candidates on them, and every release uses them again.
- **Old, small data.** Amounts are in Deutsche Mark, after a transformation that is not documented.
- **Calibration** is checked coarsely, by the Brier score and by group. The threshold assumes calibrated probabilities, and for three of the six judged groups they do not fit.
- **No outcomes after release.** The drift report sees inputs and scores. It cannot see whether the model still predicts defaults correctly.
- **Unusual numbers get no warning.** An answer that was never in the training data, such as the purpose `education`, goes to review. A number inside the accepted range but beyond the data, such as a duration of 100 months, is scored like any other.
- **Reasons** are risk-raising factors of this model, one answer at a time. They do not add up to the score. A reason is not a cause: here, applicants with real estate have the highest bad rate of the property groups (44%).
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
