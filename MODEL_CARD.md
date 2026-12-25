# Model card: credit-risk-sgc

| | |
|---|---|
| Model | Logistic regression (scikit-learn), trained with a penalty of 0.3 on the approval gap by age |
| Output | Probability of a bad credit, a decision (`approve` or `review`), and up to 3 reasons |
| Decision threshold | 1/6, from the costs in the dataset: 5 for approving a bad applicant, 1 for reviewing a good one |
| Inputs | 17 answers. Personal status (which includes sex), age and foreign-worker status are never inputs. Age enters the penalty in training, and nothing else |
| Format | skops, loaded with an allow-list of types kept in the code |

## Intended use

A worked example of how to train, check, release, serve and monitor a model. It is not fit for real lending decisions. The service recommends: it has no queue for the reviews and does not know who reviewed what.

The costs count a review of a bad applicant as free, by a reviewer who never errs. If a review costs only staff time, the released threshold beats reviewing everyone only when that time costs more than 0.54, or 11% of the loss from one bad loan. With 5% bad loans, a realistic share, it would be worse than approving everyone: 0.50 per applicant against 0.25 ([both tables](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/RESULTS.md#when-the-model-is-worth-using-make-audit)).

## Data

[South German Credit](https://doi.org/10.24432/C5X89F) (UCI, 2019, CC BY 4.0): 1,000 loans from 1973 to 1975, 700 good and 300 bad, with 20 attributes. `make data` downloads it and checks its hash. It is not in this repository. [schema.py](src/credit_risk/schema.py) has every column, and a test compares it with the [published code table](tests/codetable.txt).

- Bad credits are heavily oversampled, so the probabilities do not describe real applicants. The threshold is right only for a population like this sample.
- One code of personal status covers non-single women and single men. Sex cannot be recovered, so a difference by sex would go unseen.
- Amounts are in Deutsche Mark, after a transformation that is not documented.
- The rows describe real people, without names. The sources do not say whether they agreed to this use.

## Performance

On 200 held-out applicants the ROC AUC is 0.736 and the cost 0.670 per applicant. Reviewing everyone costs 0.700. The 95% interval of that saving goes from -0.175 to +0.215, so it does not show that the model beats no model. Earlier versions used the same rows.

The other figures describe the same recipe, trained again. Version 1 was stored without its recipe, so its own are unavailable. Out of fold on the training rows the saving is 0.143 (0.064 to 0.217), but those rows also chose the model. [All results](RESULTS.md).

## Fairness

The aim is that good applicants are approved at the same rate in both age groups. The penalty narrows the difference in mean log-odds between them, and the search looks for a ratio of 0.80. That number comes from US employment guidance. Here it is a target and a warning level, not a legal limit.

What remains is published as warnings, and none of them blocks a release ([figures by group](RESULTS.md#decisions-by-group-make-pipeline)):

- Good applicants under 26 are approved at 0.807 of the rate of the older ones. There are only 83 of them, and the 95% interval was 0.61 to 1.01 (earlier: the [results](RESULTS.md) say what that means), so the target is not shown to be met. Among all applicants the ratio is 0.750.
- The penalty also approves more applicants under 26 who do not repay: 0.171 of 63 people, against 0.119 without it.
- "Female: single" good applicants are approved at 0.794 of the highest rate, down from 0.856 without the penalty. They are 58 people.
- The model underestimates the risk of applicants under 26 (0.342 predicted, 0.432 observed) and of "female: non-single or male: single" (0.293 and 0.366). It overestimates that of "male: married/widowed" (0.313 and 0.262).

## Limitations

- A model without the penalty would beat it: 0.570 against 0.670 on the held-out rows. Version 1 was released before CI compared a new model with the released one.
- `--promote` skips the search for a fairer version, so a model promoted by hand could be cheaper and less fair. CI does not use that option.
- The drift report sees inputs and scores. Nothing shows whether the model still predicts defaults correctly.
- A number inside the accepted range but beyond the data, such as a duration of 100 months, is scored without a warning.
- Reasons are risk-raising factors of this model, one answer at a time. They do not add up to the score, and they are not causes.
- Leaving out protected attributes does not remove what correlates with them. Groups under 50, such as the foreign workers, are not judged.

## Regulation

Nothing here has been assessed for conformity, and this is not legal advice. Assessing the creditworthiness of people is high-risk under the EU AI Act (Annex III, point 5(b)), whose obligations for it apply from 2 December 2027. The Consumer Credit Directive (EU) 2023/2225, applying from 20 November 2026, gives the applicant a right to human intervention and an explanation. In SCHUFA (C-634/21) the Court of Justice held that a credit score can itself be an automated decision under GDPR Art. 22. Here the model alone approves, but never refuses. Whether a lender may use age in training is a legal question. The [longer map](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/MODEL_CARD.md#regulation) lists what is missing for each article.
