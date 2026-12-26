# Instructions for coding agents

People follow [CONTRIBUTING.md](CONTRIBUTING.md), which agrees with these rules.

## The project

A pipeline that releases a new model only if it is shown to make cheaper decisions than the one in use. Credit risk is the example. It is not fit for real lending decisions.

Each fact has one home: numbers in [RESULTS.md](RESULTS.md), commands for releases, roll back and drift in the [runbook](docs/runbook.md), use, limits and data in the [model card](MODEL_CARD.md), choices in the [decisions](docs/decisions.md), security in [SECURITY.md](SECURITY.md), settings in [params.yaml](params.yaml), the data contract in [schema.py](src/credit_risk/schema.py). Elsewhere, link to it.

## Commands

Run `make lint` and `make test` before a pull request.

- `make install`: create `.venv` from `uv.lock`
- `make demo`: a weaker model is refused and a better one accepted, and export, manifest, audit and API must agree on the winner each time
- `make data`: download and fingerprint the dataset
- `make train`: an experiment with the model in `params.yaml`. It never changes the registry
- `make pipeline`: choose a model and a fairness penalty, train it, promote it if it is better
- `make audit`: the exported model against the policies without a model
- `make faults`: plant twelve faults, one at a time, and check that the tests catch each one. Seven are faults this project really had, and five are new
- `make ui`: MLflow at http://localhost:5000
- `make serve`: the API at http://localhost:8000
- `make test`: the tests, on synthetic data
- `make lint`: ruff, and zizmor on the workflows
- `make export`: write the champion to `dist/model` and the release manifest beside it
- `make image smoke kind`: build the image, run it, deploy it to a local cluster

## Working rules

- Use one branch and one pull request per change. Never commit to `main`.
- Stop at the pull request. A person merges, tags and releases.
- Write Conventional Commits, without trailers.
- Write a significant choice down as proposed in [docs/decisions.md](docs/decisions.md) before any code. The page holds at most eight.
- Stay in scope. Name anything else you find and leave it alone.
- Back every claim with evidence: a CI run, a file or the output of a command.
- Never hide a failing command. Report it and say why it failed.
- Never weaken a gate, a test or the vulnerability scan to get a green run.
- Never add secrets, personal data or real applicant rows.
- Do nothing destructive: no force push, no hard reset.

## Facts that surprise people

- scikit-learn 1.7, pandas 2 and Python 3.12 are held on purpose. See [decision 8](docs/decisions.md).
- A new model that passes the gates is still refused if it does not beat the champion. That is expected ([decision 1](docs/decisions.md)).
- In CI the champion is the model of the published image, and any problem with it stops the run. Never turn such a failure into "no champion" ([decision 2](docs/decisions.md)). A local registry starts empty.
- A report about the released model reads the exported file or the release manifest, never the last run or a new fit ([decision 3](docs/decisions.md)). Open a stored model with `open_model` and decide with `decide`, everywhere.
- "Confidence" in the settings is the share of resamples with a saving, not the probability that it is real ([decision 1](docs/decisions.md)).
- A review of a bad applicant is counted as free. Do not repeat a cost figure without that assumption ([decision 6](docs/decisions.md)).
- The model is chosen on the training rows only, and a tie goes to the simpler one. Never use the held-out rows to choose ([decision 4](docs/decisions.md)).
- Age is used in training only, for the fairness penalty. Never make age an input of the model or the API. A ratio below 0.80 is a warning and never blocks a release ([decision 5](docs/decisions.md)). Neither does the calibration warning, whose limit is fixed.
- `/predict`, the metric names, the keys of `params.yaml` and the `make` targets are a public interface ([versions](CONTRIBUTING.md#releases)).
- `train` in CI compares RESULTS.md with its own numbers. If they differ, find out why before you change the document.
- Sex is not recoverable from the data. Never derive it ([decision 5](docs/decisions.md)).
