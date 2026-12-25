# Changelog

All notable changes to this project are written down here. The format is [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and versions follow [SemVer 2.0.0](https://semver.org/spec/v2.0.0.html) as set out in [record 0013](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0013-use-semver-changelog-and-conventional-commits.md).

Versions 0.1.0 and 0.2.0 were never tagged. Their entries were written afterwards from the git history: 0.1.0 is commit `34d6c99` and 0.2.0 is commit `70ddd7f`, both from 10 December 2026.

## [Unreleased]

## [2.0.0] - 2026-12-25

An outside review found that a refused model could appear in the report about the released one, and that several checks accepted broken input. This version corrects both. The released model does not change. A version 1.1.1 was prepared and never released: its changes are part of this one.

### Upgrading from 1.x

- `/predict` refuses `true`, numbers sent as text and durations that are not whole months.
- `default_probability` and `threshold` are not rounded any more. The response has the new fields `model_run_id` and `unsupported_answers`, and an applicant with an unsupported answer gets `review` whatever the score ([record 0031](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0031-refuse-or-refer-what-the-model-cannot-judge.md)).
- `make train` no longer registers or promotes a model. Use `make pipeline`, or `python -m credit_risk.train --promote` ([record 0029](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0029-describe-a-release-from-the-exported-file.md)).
- `deploy/k8s.yaml` is now a template for `scripts/deploy.py` and cannot be applied by itself.
- `python -m credit_risk.monitor` ends with 0 to 4 instead of 0 or 1 ([runbook](docs/runbook.md#check-for-drift)).

### Added

- `make demo`: on made-up data a weaker model is refused and a better one is accepted. Each time export, manifest, audit and live API have to name the same winner.
- `make faults`: twelve faults are planted one at a time, and the tests have to catch each one. Seven are faults that this project really had and this version repaired. Five are new and attack the main claim. CI runs it.
- `dist/manifest.json`, the release manifest: incumbent, challenger, winner and outcome, with runs, file hashes, exact thresholds and held-out decisions. The recipe and its out-of-fold figures are stored inside each new model.
- The tests of the outside review, as [test_release_contracts.py](tests/test_release_contracts.py), and tests of each outcome of a release, the scripts and the deployment.
- CI deploys one image, replaces it and goes back, and checks the image and the model of every replica.
- The results have both outcomes for each group.
- A [runbook](docs/runbook.md) for releases, roll back and drift.

### Changed

- The audit, the summary in CI and the check of RESULTS.md describe the released model from its exported file. Figures of a challenger are named as such.
- The drift report looks at the latest 400 predictions of the latest roll-out. It tells no drift, watch, act, too few and error apart.
- An export is complete and checked before it replaces the earlier one. Name and alias come from `params.yaml` in every command.
- The check of RESULTS.md defines headers and precision itself, and can write the tables.
- The documents are much shorter, and each fact has one home. Eight decisions on [one page](docs/decisions.md) replace 31 records, and the model card describes the data.
- The figure behind the cost gates is called the share of resamples, not a confidence ([record 0030](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0030-say-what-the-evidence-for-a-saving-is.md) supersedes 0028). No gate or limit changes.
- NumPy and SciPy are declared as dependencies. No version changes.
- The metric `pr_auc` in MLflow is now `average_precision`, which is what it always was.

### Removed

- The results on earlier data. They are at the tag `v1.0.0`.
- The suppression of all warnings in the commands and the tests.
- The development report of `make audit`: other review costs, other shares of bad applicants, random splits, dropped answers and outer folds. `make audit` keeps the report on the released model and the chart. The last version of the code and of its tables is at [commit 3dadbff](https://github.com/MaryamHajishah/mlops-credit-risk/tree/3dadbff).
- The goals, the ML Test Score, the datasheet and the assessment of the API. SECURITY.md says what the service lacks.

### Fixed

- A gate passed when a figure was not a number.
- A score below 0 or above 1 led to a decision.
- A failed export deleted the earlier one.
- A selection file could name a penalty that was never compared.
- A chosen gradient boosting stopped the audit and the check of the results.
- `scripts/smoke.py` passed a response without a decision, and `scripts/traffic.py` passed when every request had failed.
- `make kind` could leave the old pods in place.
- The documents said that equal opportunity and calibration cannot both hold, that the break-even of 0.54 holds in general, and that a lucky model is refused.
- SECURITY.md and the Dependabot settings said that alerts and security updates are switched off. Both are on.

## [1.1.0] - 2026-12-25

CI now compares a new model with the one that is really released, and the documents say when the model is not worth using. The released model does not change.

### Added

- In CI, the champion is the model of the published image. Its signature is checked first, and a missing, unsigned or unreadable model stops the run ([record 0026](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0026-restore-the-champion-from-the-released-image.md)).
- CI fails if the challenger was refused and the exported model differs from the released one, or if a promoted model keeps the old version.
- A second cost gate: the bootstrap confidence that the model costs less than no model, out of fold on the training rows, must be 0.90 or more. The setting is `gates.min_saving_confidence`, and a file without it gets that value ([record 0028](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0028-require-evidence-that-the-model-beats-no-model.md)).
- `make audit` prints what the model costs for other costs of a review and other shares of bad applicants, the 95% interval of the approval ratio by age, and the effect of each of the 17 answers ([record 0027](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0027-say-what-a-review-is-assumed-to-cost.md)).
- `GET /` leads to `/docs`. It answered 404.
- A test runs the audit from start to end, and coverage no longer leaves it out.

### Changed

- The tag `latest` moves to a new image only after both of its signatures exist, and never back to an older commit.
- README, model card and results say that a review of a bad applicant is counted as free, and that at 5% bad loans the released threshold would be worse than approving everyone.
- The ratio of 0.807 by age is shown with its interval of 0.61 to 1.01. The documents no longer say that the target of 0.80 is reached.
- The released model of 1.0.0 was published without a comparison with the one before it. The results and the model card now say so.
- Data 2 of the ML Test Score counts as done by hand. The final score stays 2.5.

## [1.0.0] - 2026-12-25

The first version with a stable interface: the request and response of `/predict`, the metric names, the keys of `params.yaml`, the `make` targets and the model format change incompatibly only with a new major version ([record 0025](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0025-promise-stable-interfaces-from-1-0-0.md)). It is still a demonstration and not fit for real lending. The released model and its results are those of 0.6.0, and no dependency changed.

### Added

- A warning when the observed bad rate of a judged group is more than 1.96 standard errors from its mean predicted risk, in the output of the run, its MLflow tags and the job summary. It flags three groups at the moment and never blocks a release ([record 0024](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0024-warn-about-calibration-by-group.md)).
- The metric `credit_risk_invalid_scores_total`.
- A test that runs the roll back command of the README against a running API.
- CodeQL analyses the Python code and the workflows on pull requests, on `main` and weekly.
- SECURITY.md assesses the first Scorecard results and a known vulnerability in Pillow, which is not in the image.

### Changed

- A model that gives no finite score for a made-up applicant is not taken into service. The old model keeps serving, or `/ready` answers 503 if there is none.
- The README starts with what the project does, what it found and what it is not.

### Fixed

- A score of nan or minus infinity became the decision `approve`, and plus infinity became `review`. `/predict` now answers with a 500 and no decision, and the score stays out of the other metrics and the prediction log.
- The README says that its roll back command does not change an image, which has its model inside.
- The datasheet says that age is also used in training. It said that protected attributes are used only for the audit.
- SECURITY.md and the README say that Dependabot proposes direct dependencies only.

## [0.6.0] - 2026-12-25

### Added

- An assessment against the 28 tests of the [ML Test Score](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/ml-test-score.md), with a final score of 2.5, and one against the [OWASP API Security Top 10 2023](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/api-security.md). Three of its risks are not met: the API has no access control of its own ([record 0023](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0023-leave-access-control-to-a-gateway.md)).
- `/predict` refuses a request body over 16 KiB with a 413.
- CI fails if a table of the release, the choices or the groups in RESULTS.md differs from the numbers of the run, and a test fails if the version numbers disagree.
- A weekly OpenSSF Scorecard run, with its results under code scanning.
- Each line of the prediction log names the training run of the model (`model_run_id`).

### Changed

- The Kubernetes deployment has its own namespace, `credit-risk`, which enforces the Restricted profile of the Pod Security Standards. An earlier deployment in another namespace is not moved: delete it by hand.
- `params.yaml` accepts only `C` and `max_iter` for the logistic regression, and `n_estimators`, `learning_rate` and `max_depth` for gradient boosting.
- A newer push to `main` no longer cancels a CI run that has started.
- Record 0010 is replaced by [record 0022](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0022-use-a-synthetic-input-example.md): the example applicant has no part in the reasons.
- Locked update: MLflow 3.18.2, which is also the new minimum version of `mlflow-skinny`.

### Fixed

- The drift report stops when a model input is missing from the log. It used to leave the input out and could report "no drift".
- The drift report stops when the latest predictions are from another training run than the model they are compared with, and it does not mix two models that have the same version number.
- The drift report tells apart numbers that differ after the sixth digit, in an input with 10 values or fewer.
- A gate set to nan, an infinite cost and an empty data hash are refused. Each of them switched a check off.
- A setting such as `class_weight` is refused. The fit with a fairness penalty ignored it, and the run recorded it.
- An unknown name after `--model` gives an error that lists the valid ones.
- The vulnerability scan reads `.trivyignore.yaml` when it exists, as SECURITY.md says, and CI states the Trivy version.

### Security

- Promotion loads the champion with the allow-list of types in this repository. It used to trust the list inside the model file, so a tampered file could run code.
- A new prediction log can be read only by the user that runs the service.
- The pods get no service account token.

## [0.5.0] - 2026-12-24

### Changed

- **Breaking:** a reason in the response of `/predict` has no `typical` field any more, and `effect` is measured against the average over all applicants instead of the most common answer. An answer that is average or better is never a reason ([record 0020](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0020-give-reasons-against-the-average-applicant.md)). A model trained by an earlier version still serves, with no reasons.
- `make pipeline` chooses one of three candidates by repeated cross-validation on the training rows and trains only that one. A tie goes to the simpler model ([record 0019](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0019-choose-the-candidate-by-cross-validation.md)). The champion is still a logistic regression.
- The held-out cost of the released model is 0.670 per applicant. It was 0.570 without the penalty.
- The fairness audit gives no ratio for a group under 50 rows and never uses such a group as the reference. It also reports the ratio among good applicants.
- Each training run measures the audit on out-of-fold decisions for the training rows instead of the held-out rows, and `make audit` averages its group figures over the same repeats as the model choice.
- Locked update: uvicorn 0.58.0, which is also the new minimum version.

### Added

- A logistic regression is trained with a penalty on the approval gap by age among good applicants. Its strength is chosen by cross-validation on the training rows. Age is used in training only, and the API still refuses it ([record 0021](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0021-train-for-equal-opportunity-by-age.md)).
- An approval ratio below 0.80 is a warning in the run, its MLflow tags and the job summary. It does not block a release.
- The audit shows the mean predicted risk of each group next to the observed one.
- `python -m credit_risk.select`, and the settings `selection` and `fairness` in `params.yaml`.
- The job summary in CI shows the choice of the model and of the penalty, the warnings and the approval rates by group.

### Fixed

- Publishing waits until the registry returns the pushed digest. Signing failed once because it started 2 seconds after the push.

## [0.4.0] - 2026-12-23

### Changed

- **Breaking:** the fields and accepted values of `/predict` are those of South German Credit. Old names such as `checking_status` and `credit_amount` get a 422, and `installment_rate`, `present_residence`, `number_credits` and `people_liable` are categories instead of numbers. The README has a full request.
- **Breaking:** models are registered as `credit-risk-sgc`. A model registered as `credit-risk` needs the old columns, so this version does not serve it.
- The data is South German Credit (UCI dataset 522, CC BY 4.0) instead of the Statlog copy from OpenML, whose labels are wrong for many columns ([record 0017](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0017-use-the-south-german-credit-release.md)).
- All results are measured again. The champion is still the logistic regression.
- The audit reports age, foreign worker and the four codes of personal status, with the size and bad rate of each group, and marks a group under 50 rows as too small to judge ([record 0018](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0018-audit-only-groups-the-data-can-recover.md)).

### Added

- A datasheet with the codebook, the licence and what is not known about the data.
- The download checks the SHA-256 of the file, has a timeout and is tried three times. A code that is not in the code table stops it.
- Tests that compare every label with the published code table.

### Removed

- The approval rates by sex. The data cannot tell the sexes apart.

### Fixed

- Reasons name what the applicant answered. With the Statlog labels, "no checking" stood for the best account status.
- The example request is made up. The earlier one had the values of an applicant in the dataset.

## [0.3.0] - 2026-12-23

### Added

- Each decision returns up to 3 reasons: the answers that raise the risk most compared with a typical applicant.
- A made-up typical applicant is stored with the model as its input example, and `make export` fails if the model cannot score it.
- The model card maps the code to the EU AI Act, the Consumer Credit Directive and GDPR Art. 22.
- Dependabot proposes weekly updates to the actions, `uv.lock` and the base images, for releases at least 7 days old.
- Goals and standards, decision records 0001 to 0016, `AGENTS.md`, `CONTRIBUTING.md`, a pull request template and this changelog.
- A dev container definition for the development environment.

### Changed

- MLflow telemetry is off in the Makefile, CI and the image.
- The CI actions moved to new major versions: checkout 7, setup-uv 10, upload-artifact 7 and download-artifact 8.
- Locked updates: FastAPI 0.168.1, MLflow 3.18.1, prometheus-client 0.27.0, uvicorn 0.57.0, PyYAML 6.0.5 and ruff 0.17.7. Their minimum versions moved with them, except for the full `mlflow` package.
- The minimum version of pandera is 0.36.0.
- Dependabot holds Python, pandas 3 and new scikit-learn minor versions until a decision record settles them.
- Dependabot commits follow Conventional Commits.

### Fixed

- The README and the model card give the years of the data as 1973 to 1975. They said the 1990s.
- The README, the model card and RESULTS.md say that the figures by sex are not valid.

### Security

- The image build installs Debian package updates, which fixes the 9 HIGH findings that had blocked publishing.
- CI blocks an image with a HIGH or CRITICAL vulnerability that an update would fix.
- The published image carries signed SLSA build provenance and a signed CycloneDX SBOM.
- Actions are pinned by commit SHA and base images by digest, checkouts do not keep the token, and `make lint` runs zizmor on the workflows.
- `SECURITY.md` sets out how to report a vulnerability and the policy for the image.

### Known issues

- The audit by sex is not valid, because the dataset cannot tell the sexes apart ([record 0006](https://github.com/MaryamHajishah/mlops-credit-risk/blob/3dadbff/docs/decisions/0006-exclude-and-audit-protected-attributes.md)). The figures stay in the documents until the data is corrected.
- The documents misdate the dataset in every version before this one. They say the 1990s, and the data is from 1973 to 1975.

## [0.2.0] - 2026-12-10

### Added

- A data contract in one file, from which the validation, the API request model and the test data are built, and a pinned SHA-256 of the data.
- Gates on Brier skill and on cost, next to the one on ROC AUC.
- A baseline candidate, and `make pipeline` to train three candidates and promote one.
- Drift monitoring with PSI, Prometheus metrics and a prediction log.
- An audit of cost, stability and approval rates by group (`make audit`).
- `/ready` and `/metrics` endpoints, and a check for a new champion every 60 seconds.
- A Kubernetes deployment, and CI jobs that smoke test the image, deploy it to kind and publish it.
- A model card and the MIT licence.

### Changed

- The decision threshold comes from the cost matrix (1/6). It was 0.50.
- A challenger is promoted on cost with a paired bootstrap. It was promoted on a higher ROC AUC.
- Sex and marital status, age and foreign-worker status are no longer model inputs, and the API refuses them.
- The champion is baked into the image. It was loaded from the registry.
- Models are stored as skops files, and the API refuses pickled models.
- MLflow 3 replaces MLflow 2.16, and dependencies are locked in `uv.lock`. `requirements.txt` is gone.

### Fixed

- A registry error stops the run. It used to promote any model.
- An empty cell in the data fails validation. It used to become the text `nan`.
- An unknown category gets a 422. The API used to accept any text.

## [0.1.0] - 2026-12-10

### Added

- Data validation, training with MLflow tracking, a gate on ROC AUC and a model registry with a `champion` alias.
- A FastAPI service that serves the champion, a Dockerfile, tests on synthetic data and a CI workflow.

[Unreleased]: https://github.com/MaryamHajishah/mlops-credit-risk/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/MaryamHajishah/mlops-credit-risk/releases/tag/v1.0.0
[0.6.0]: https://github.com/MaryamHajishah/mlops-credit-risk/releases/tag/v0.6.0
[0.5.0]: https://github.com/MaryamHajishah/mlops-credit-risk/releases/tag/v0.5.0
[0.4.0]: https://github.com/MaryamHajishah/mlops-credit-risk/releases/tag/v0.4.0
[0.3.0]: https://github.com/MaryamHajishah/mlops-credit-risk/releases/tag/v0.3.0
[0.2.0]: https://github.com/MaryamHajishah/mlops-credit-risk/commit/70ddd7f
[0.1.0]: https://github.com/MaryamHajishah/mlops-credit-risk/commit/34d6c99
