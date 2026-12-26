# Decisions

The eight choices that shape this project. The numbers in brackets are the older, longer records, which are kept at [commit 3dadbff](https://github.com/MaryamHajishah/mlops-credit-risk/tree/3dadbff/docs/decisions).

## 1. A new model must be shown to be cheaper

A challenger replaces the champion only if it costs less on the same held-out applicants in at least 0.90 of the bootstrap resamples. A tie keeps the champion. The champion is scored again each time, so an old metric is never compared.

The price: 200 held-out rows are few, so a small real improvement is often refused. The share of resamples is not the probability that the saving is real. (0003, 0028, 0030)

## 2. The champion is the model of the published image

CI starts with an empty registry. It takes the champion out of the signed image, after checking the signature. If the challenger is refused, the next image gets the same model, byte for byte. A missing image, a bad signature or an unreadable model stops the run and never counts as "no champion". Only a new `promotion.registered_model` starts without one.

The price: no pull request passes while GitHub's registry or attestation service is down. (0004, 0005, 0026)

## 3. A release is described from the exported file

The manifest, the audit, the CI summary and the API all open the stored model with `open_model` and decide with `decide`. None of them uses the last training run or a new fit. Before version 2.0.0 the audit did, and it described a refused model as the released one.

Plain training is an experiment and changes nothing in the registry. Models are skops files, loaded with a list of allowed types that is kept in the code. (0007, 0029)

## 4. The held-out rows never choose the model

Three model types are compared by repeated cross-validation on the training rows. The simplest one within one standard error of the best is trained. The held-out rows then judge that one model. (0019)

## 5. Fairness by age is trained for, and the remaining gap is published

A penalty narrows the gap in approval between good applicants under 26 and the others. The search takes the smallest penalty that reaches a ratio of 0.80 at about the lowest cost. Age is used in training only and is never an input of the model or the API.

A ratio below 0.80 is a warning, and so is a group whose predicted risk is more than 1.96 standard errors from the observed one. Neither blocks a release. Sex cannot be recovered from the data, so no figure by sex is derived. (0006, 0018, 0021, 0024)

## 6. The threshold comes from the cost matrix

Approving a bad applicant costs 5 and reviewing a good one costs 1, so an applicant goes to review from a probability of 1/6. This assumes calibrated probabilities, that a review of a bad applicant is free, and that the reviewer never errs. The [model card](../MODEL_CARD.md#intended-use) says when the model is not worth using. (0002, 0027)

## 7. What the model cannot judge is refused or goes to a person

Invalid input gets an error. A valid answer that the model never saw in training goes to review, whatever the score. A score that is not a probability gives an error and no decision. Each decision comes with up to three reasons, measured against the average applicant. (0009, 0020, 0031)

## 8. Python 3.12, pandas 2 and scikit-learn 1.7 are held

A saved model loads safely only with the scikit-learn minor version that wrote it, so an upgrade needs a retrain. pandas 3 failed five tests of the data checks. A new Python version has to change in `.python-version`, `uv.lock` and the Dockerfile together. Each move is open and gets its own pull request. (0014, 0015, 0016)
