---
status: accepted
date: 2026-12-24
decision-makers: project maintainer
---

# Choose the candidate by repeated cross-validation and the one-standard-error rule

This adds a step before [record 0003](0003-promote-on-cost-with-a-paired-bootstrap.md), which stays accepted.

## Context and Problem Statement

`make pipeline` trained three candidates and compared each of them with the champion on the same 200 held-out rows. The rows that chose the model were then also the rows that judged it, and the order of the candidates decided which one was promoted without a comparison. How is one candidate chosen, so that the held-out rows only have to judge it?

## Considered Options

* Repeated cross-validation on the training rows, and the simplest candidate within one standard error of the best
* Every candidate against the champion on the held-out rows, as before
* Repeated cross-validation on the training rows, and the lowest cost

## Decision Outcome

Chosen option: "Repeated cross-validation on the training rows, and the simplest candidate within one standard error of the best", because a difference inside the noise is no reason to serve a more complex model.

* The candidates are listed from simplest to most complex: baseline, logistic regression, gradient boosting.
* Each one is refitted, with its preprocessing, in 5 folds repeated 10 times. The measure is the cost per applicant at the threshold of [record 0002](0002-take-the-threshold-from-the-cost-matrix.md), averaged for each applicant over the repeats.
* The best candidate has the lowest mean cost. The simplest candidate whose mean paired difference to the best is at most one standard error of that difference is chosen.
* The repeats score the same applicants again, so they are not independent. The standard error is therefore taken over applicants and not over folds.
* Only the chosen candidate is trained on all training rows, passes through the gates and meets the champion.

The one-standard-error rule comes from Breiman, Friedman, Olshen and Stone, *Classification and Regression Trees* (1984). Hastie, Tibshirani and Friedman describe it with cross-validation in *The Elements of Statistical Learning*, section 7.10.

In a check before this record, gradient boosting cost 0.548 per applicant and logistic regression 0.558. The paired difference of 0.010 has a standard error of 0.022, so the two tie and the simpler one is chosen.

### Consequences

* Good, because the held-out rows judge one candidate per release instead of three.
* Good, because the order in which the candidates run has no effect on the choice.
* Good, because the choice rests on 800 applicants instead of 200.
* Bad, because training takes longer: 150 fits before the model that is released.
* Bad, because the rule can pass over a more complex model that is slightly better.
* Neutral, because the standard error treats applicants as independent. Models fitted on overlapping folds are not quite independent, so it is an approximation.
* Neutral, because if the baseline were within one standard error of the best, it would be chosen, fail the gates and leave the champion in place.

### Confirmation

[test_select.py](../../tests/test_select.py) checks that the choice never sees a held-out row, that the order of the run does not change it, and that training stops on a choice made with other data or other settings. The job summary of `train` shows the table.
