---
status: accepted
date: 2026-12-24
decision-makers: project maintainer
---

# Train for equal opportunity by age, and publish the gap that remains

## Context and Problem Statement

[Record 0018](0018-audit-only-groups-the-data-can-recover.md) says which groups the audit reports. The logistic regression of [record 0019](0019-choose-the-candidate-by-cross-validation.md) approves 28% of the applicants under 26 and 45% of the others. More of the younger applicants have a bad outcome, but the gap is also there among good applicants: the younger ones are approved at 0.72 of the rate of the others. What should training do about it?

## Considered Options

* A penalty in training on the gap among good applicants, and a warning about what remains
* Report only
* Reweighing the training rows, so that age group and outcome are independent
* Dropping inputs that stand in for age
* Different thresholds by age group
* Blocking a release on a limit

The first four, measured out of fold on the 800 training rows, with the folds of record 0019:

| Option | Cost per applicant | Approval ratio, under 26 to the others | Ratio among good applicants |
|---|---|---|---|
| Penalty of 0.3 | 0.557 | 0.750 | 0.807 |
| Report only | 0.558 | 0.617 | 0.718 |
| Reweighing | 0.553 | 0.675 | 0.773 |
| Dropping one input, the best of 17 (housing) | 0.551 | 0.642 | 0.747 |

## Decision Outcome

Chosen option: "A penalty in training on the gap among good applicants, and a warning about what remains", because it is the only one of the four that reaches a ratio of 0.80 among good applicants, and its cost in cross-validation is the same within the noise.

* The aim is equal opportunity: good applicants should be approved at the same rate in both age groups. Kozodoi, Jacob and Lessmann (2022) recommend separation, which asks for equal error rates, as the fairness criterion for credit scoring, and find that methods which act during training give a good balance between profit and fairness.
* The loss is that of the logistic regression plus `penalty * n * d^2 / 2`. Here `n` is the number of training rows and `d` is the difference in mean log-odds between applicants under 26 and the others, among good applicants.
* The penalties 0, 0.03, 0.1, 0.3 and 1 are compared on the training rows, on the folds of record 0019. Among those whose cost is within one standard error of the cheapest, the smallest that reaches the target ratio among good applicants is taken. If none reaches it, the one with the highest ratio is taken. This is a search for a less discriminatory model of equal performance, as Gillis, Meursault and Ustun (2024) describe.
* The target is 0.80. The number comes from US employment guidance, the "four-fifths rule". Here it is a target and a warning level, not a legal limit.
* After training, any judged group with a ratio below the target gives a warning in the output of the run, its MLflow tags and the job summary. A warning never blocks a release. The gates of the held-out rows are unchanged.
* A group under 50 applicants is shown but not judged, and is never the reference for a ratio. For the ratio among good applicants, the 50 are good applicants.
* If another model type is chosen, it is trained without a penalty, and a warning says that no fairer version was searched.

Why the other options were refused:

* "Report only" leaves a gap that training can narrow at no measured cost in cross-validation.
* Reweighing and dropping inputs narrow it less, and neither reaches the target.
* Different thresholds by age group need the applicant's age for each decision, and decide by it. The API does not ask for age.
* A limit that blocks a release would need an exception or an arbitrary level as long as a gap remains. It would not make the model fairer.

### Consequences

* Good, because the served model never sees age. It is used in training only, and the API still refuses it.
* Good, because the saved model is an ordinary scikit-learn logistic regression, so storage, serving and reasons do not change.
* Bad, because the model then underestimates the risk of younger applicants as a group: 0.342 on average, against 0.432 observed (0.380 without the penalty). Equal opportunity and calibration cannot both hold when the bad rates of the groups differ.
* Bad, because on the 200 held-out rows the penalty costs 0.100 more per applicant (0.670 against 0.570). Over 50 random splits it costs 0.014 more on average (sd 0.040), and the fixed split is the only one of the 50 with a cost of 0.10 or more. The held-out rows did not take part in the choice and were not used to change it.
* Bad, because on those rows the model without the penalty would keep its place as champion: under the rule of [record 0003](0003-promote-on-cost-with-a-paired-bootstrap.md) the penalised one has a confidence of 0.01, and 0.90 is needed. It becomes champion only where the registry is empty, as in CI.
* Bad, because the penalty was chosen on 83 good applicants under 26, so the ratios are uncertain.
* Bad, because a gap for another group can grow: among good applicants, "female: single" goes from 0.856 to 0.794, which is a warning. That group has 58 good applicants.
* Neutral, because using age in training is itself a legal question that a real lender would have to settle first.

### Confirmation

[test_penalty.py](../../tests/test_penalty.py) checks that the penalty narrows the gap on made-up data and that a penalty of 0 gives scikit-learn's own coefficients. [test_select.py](../../tests/test_select.py) checks the rule and that the choice never sees a held-out row. `test_age_is_not_an_input_of_a_model_trained_with_the_penalty` and `test_an_approval_gap_is_a_warning_and_never_blocks` are in [test_train.py](../../tests/test_train.py). `make audit` prints the comparison with reweighing and dropped inputs.

### Sources

* N. Kozodoi, J. Jacob and S. Lessmann, "Fairness in Credit Scoring: Assessment, Implementation and Profit Implications", 2022, https://arxiv.org/abs/2103.01907
* T. Gillis, V. Meursault and B. Ustun, "Operationalizing the Search for Less Discriminatory Alternatives in Fair Lending", FAccT 2024, https://facctconference.org/static/papers24/facct24-27.pdf

Added on 2026-12-25: one claim above is wrong, and one cost is missing. Equal approval rates among good applicants and calibration can both hold when the bad rates differ. Example: each group has 9 good and 1 bad applicant at a score of 0.10. Above the threshold, group A has 9 good and 3 bad at 0.25, and group B 9 good and 9 bad at 0.50. Every score is calibrated, and both groups approve half of their good applicants. Here the penalty itself moves the predicted risk. It also raises the share of bad applicants under 26 who are approved, from 0.119 to 0.171 of 63 people.
