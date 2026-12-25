# Decision records

Read these five first:

1. [0003](0003-promote-on-cost-with-a-paired-bootstrap.md): a new model must be shown to be cheaper.
2. [0026](0026-restore-the-champion-from-the-released-image.md): it is compared with the model that is really released.
3. [0029](0029-describe-a-release-from-the-exported-file.md): a release is described from the exported file, never from the last run.
4. [0019](0019-choose-the-candidate-by-cross-validation.md): the held-out rows never choose the model.
5. [0021](0021-train-for-equal-opportunity-by-age.md): fairness by age is trained for, and the gap is published.

## All records

A record starts as proposed and becomes accepted when its decision is made. An accepted record is not rewritten: a new record supersedes it, and the old one is marked superseded. A dated line at the end can say that a gap was closed later, or that a claim was wrong.

| Number | Title | Status |
|---|---|---|
| [0001](0001-apply-debian-updates-at-image-build.md) | Apply Debian package updates when the image is built | accepted |
| [0002](0002-take-the-threshold-from-the-cost-matrix.md) | Take the decision threshold from the cost matrix | accepted |
| [0003](0003-promote-on-cost-with-a-paired-bootstrap.md) | Promote a challenger on cost, with a paired bootstrap | accepted |
| [0004](0004-track-and-register-models-in-mlflow.md) | Track and register models in MLflow with SQLite and a champion alias | accepted |
| [0005](0005-bake-the-model-into-the-image.md) | Bake the model into the image | accepted |
| [0006](0006-exclude-and-audit-protected-attributes.md) | Keep protected attributes out of the model and audit by group | superseded by [0018](0018-audit-only-groups-the-data-can-recover.md) |
| [0007](0007-store-models-as-skops-files.md) | Store models as skops files with an allow-list of types | accepted |
| [0008](0008-compute-drift-with-psi-in-numpy.md) | Compute drift with PSI in NumPy | accepted |
| [0009](0009-give-reasons-by-replacing-one-answer.md) | Give reasons by replacing one answer with the typical value | superseded by [0020](0020-give-reasons-against-the-average-applicant.md) |
| [0010](0010-use-a-synthetic-input-example.md) | Use a synthetic applicant as the MLflow input example | superseded by [0022](0022-use-a-synthetic-input-example.md) |
| [0011](0011-pin-and-sign-the-supply-chain.md) | Pin and sign the supply chain | accepted |
| [0012](0012-change-main-through-pull-requests.md) | Change main only through squash-merged pull requests | accepted |
| [0013](0013-use-semver-changelog-and-conventional-commits.md) | Use SemVer, Keep a Changelog and Conventional Commits | accepted |
| [0014](0014-move-to-python-3-13.md) | Move to Python 3.13 | proposed |
| [0015](0015-move-to-pandas-3.md) | Move to pandas 3 | proposed |
| [0016](0016-move-to-a-newer-scikit-learn.md) | Move to a newer scikit-learn minor version | proposed |
| [0017](0017-use-the-south-german-credit-release.md) | Use the South German Credit release | accepted |
| [0018](0018-audit-only-groups-the-data-can-recover.md) | Keep protected attributes out and audit only groups the data can recover | accepted |
| [0019](0019-choose-the-candidate-by-cross-validation.md) | Choose the candidate by repeated cross-validation and the one-standard-error rule | accepted |
| [0020](0020-give-reasons-against-the-average-applicant.md) | Give reasons against the average applicant | accepted |
| [0021](0021-train-for-equal-opportunity-by-age.md) | Train for equal opportunity by age, and publish the gap that remains | accepted |
| [0022](0022-use-a-synthetic-input-example.md) | Use a synthetic applicant as the MLflow input example, and only for that | accepted |
| [0023](0023-leave-access-control-to-a-gateway.md) | Leave authentication and rate limits to a gateway, and say so | accepted |
| [0024](0024-warn-about-calibration-by-group.md) | Warn when the predicted risk of a group does not fit the observed risk | accepted |
| [0025](0025-promise-stable-interfaces-from-1-0-0.md) | Say what version 1.0.0 promises, and what it does not | accepted |
| [0026](0026-restore-the-champion-from-the-released-image.md) | Restore the champion in CI from the released image | accepted |
| [0027](0027-say-what-a-review-is-assumed-to-cost.md) | Say what a review is assumed to cost, and when the model is not worth using | accepted |
| [0028](0028-require-evidence-that-the-model-beats-no-model.md) | Require evidence that the model costs less than no model | superseded by [0030](0030-say-what-the-evidence-for-a-saving-is.md) |
| [0029](0029-describe-a-release-from-the-exported-file.md) | Describe a release from the exported file, and separate experiments from releases | accepted |
| [0030](0030-say-what-the-evidence-for-a-saving-is.md) | Say what the evidence for a saving is, and what it is not | accepted |
| [0031](0031-refuse-or-refer-what-the-model-cannot-judge.md) | Refuse what is not a measurement, and send to review what the model never saw | accepted |
