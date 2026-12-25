# Instructions for coding agents

These rules apply to every coding agent that works in this repository. People follow [CONTRIBUTING.md](CONTRIBUTING.md), which agrees with them.

## The project

A pipeline that trains a credit-risk model on the South German Credit dataset, releases it only if it makes cheaper decisions than the model in service, and then serves and monitors it. It is a worked example and is not fit for real lending decisions.

| What | Where |
|---|---|
| Goals and standards | [docs/standards.md](docs/standards.md) |
| Decision records | [docs/decisions/](docs/decisions/README.md) |
| Results | [RESULTS.md](RESULTS.md) |
| Model card | [MODEL_CARD.md](MODEL_CARD.md) |
| Settings of a training run | [params.yaml](params.yaml) |
| Datasheet | [docs/datasheet.md](docs/datasheet.md) |
| Data contract | [src/credit_risk/schema.py](src/credit_risk/schema.py) |
| Security policy | [SECURITY.md](SECURITY.md) |
| ML Test Score | [docs/ml-test-score.md](docs/ml-test-score.md) |
| API security | [docs/api-security.md](docs/api-security.md) |

## Commands

Run `make lint` and `make test` before a pull request.

- `make install`: create `.venv` from `uv.lock`
- `make data`: download and fingerprint the dataset
- `make train`: one run with the model in `params.yaml`
- `make pipeline`: choose one of three candidates and a fairness penalty by cross-validation, train the model and promote it if it is better
- `make audit`: cost, stability and fairness tables
- `make ui`: MLflow at http://localhost:5000
- `make serve`: the API at http://localhost:8000
- `make test`: the tests, on synthetic data
- `make lint`: ruff, and zizmor on the workflows
- `make export`: write the champion to `dist/model`
- `make image`: build the image with the champion inside
- `make smoke`: run the image and check it from outside
- `make kind`: deploy the image to a local cluster, in the namespace `credit-risk`

## Working rules

- Use one branch and one pull request per change. Never commit to `main`.
- Stop at the pull request. A person merges, tags and releases.
- Write Conventional Commits, with no AI attribution and no co-author lines.
- Write a significant choice down as a proposed record in `docs/decisions/` before any code.
- Stay in scope. Name anything else you find in the pull request and leave it alone.
- Back every claim with evidence: a CI run, a file or the output of a command.
- Never hide a failing command. Report it and say why it failed.
- Never weaken a gate, a test or the vulnerability scan to get a green run.
- Never add secrets, personal data or real applicant rows.
- Do nothing destructive: no force push, no hard reset.

## Facts that surprise people

- scikit-learn 1.7, pandas 2 and Python 3.12 are held on purpose. See records [0014](docs/decisions/0014-move-to-python-3-13.md), [0015](docs/decisions/0015-move-to-pandas-3.md) and [0016](docs/decisions/0016-move-to-a-newer-scikit-learn.md).
- A new model that passes the gates is still refused if it does not beat the champion. That is the expected result, see [record 0003](docs/decisions/0003-promote-on-cost-with-a-paired-bootstrap.md).
- In CI the champion is the model of the published image, and any problem with it stops the run. Never turn such a failure into "no champion", see [record 0026](docs/decisions/0026-restore-the-champion-from-the-released-image.md). A local registry starts empty.
- A review of a bad applicant is counted as free. Do not repeat a cost figure without that assumption, see [record 0027](docs/decisions/0027-say-what-a-review-is-assumed-to-cost.md).
- The model is chosen on the training rows only, and a tie goes to the simpler one. Never use the held-out rows to choose, see [record 0019](docs/decisions/0019-choose-the-candidate-by-cross-validation.md).
- Age is used in training only, for the penalty of a logistic regression. The penalty is chosen on the training rows, on the folds of the model choice. Never make age an input of the model or the API. A ratio below 0.80 is a warning and never blocks a release, see [record 0021](docs/decisions/0021-train-for-equal-opportunity-by-age.md). Neither does the calibration warning, whose limit is fixed, see [record 0024](docs/decisions/0024-warn-about-calibration-by-group.md).
- `/predict`, the metric names, the keys of `params.yaml` and the `make` targets are a public interface, see [record 0025](docs/decisions/0025-promise-stable-interfaces-from-1-0-0.md).
- `train` in CI compares RESULTS.md with its own numbers. If they differ, find out why before you change the document.
- Sex is not recoverable from the data. Never derive it, see [record 0018](docs/decisions/0018-audit-only-groups-the-data-can-recover.md).
