# Credit risk MLOps pipeline

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

This project trains a credit risk model, serves it as an API, and decides automatically whether a newly trained model is good enough to replace the one in use.

You send the API a loan application. It answers `approve` or `review` (a person should look at it), with the probability of default and the main reasons. The model is a simple example. Most of the work is in the pipeline around it: testing, releasing, monitoring and rolling back.

## Why

A retrained model is not always a better one. If a pipeline always ships the latest model, users can end up with a worse one. Reports can be wrong too: an early version of this project rejected a weak model, and then showed that model's numbers in the release report as if it had been released.

This pipeline is built to prevent both problems:

- A new model replaces the current one only if its mistakes cost less on the same test data.
- The release report is written from the exported model file, and CI checks that the running API uses that same model.

## How it works

```mermaid
flowchart LR
    train[Train a<br>new model] --> better{Better than<br>the current<br>model?}
    better -- yes --> replace[Accepted:<br>it takes over]
    better -- no --> keep[Rejected: the<br>current one stays]
    replace --> image[Docker image:<br>scanned, tested,<br>signed]
    keep --> image
    image --> api[API]
```

"Better" means that its mistakes cost less. Approving someone who does not repay costs 5, and sending a good applicant to review costs 1.

| Step | What happens | Tools |
|---|---|---|
| Check the data | The file must match a known fingerprint and the expected columns and values | pandera |
| Train | Three candidates are compared with cross-validation, and every run is recorded | scikit-learn, MLflow |
| Compare | Both models decide on the same 200 test applicants. The new one must be cheaper in at least 90% of random resamples of them | NumPy, MLflow model registry |
| Package | The chosen model goes into an image, which is scanned for vulnerabilities and signed | Docker, Trivy, GitHub Actions |
| Serve | The API gives a decision with reasons, and exposes metrics | FastAPI, Prometheus |
| Deploy | Images can be rolled out and rolled back | Kubernetes |
| Monitor | A report shows when new applications look different from the training data | NumPy (PSI) |

## Quick start

You need git, make and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MaryamHajishah/mlops-credit-risk
cd mlops-credit-risk
make install demo
```

The demo trains three models on made-up applicants and shows both outcomes:

| Model | What is different | Cost per applicant | Decision |
|---|---|---|---|
| 1 | The first model | 0.275 | Released |
| 2 | One important answer is missing | 0.425 | Rejected, model 1 stays |
| 3 | Better training settings | 0.167 | Accepted, replaces model 1 |

After each comparison it checks that the exported file, the release report, the audit and the live API all name the same model. If one of them disagrees, the demo fails.

To run the whole pipeline on the real data, use `make data pipeline export` and then `make serve`.

## Use the API

Start the released model:

```bash
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/maryamhajishah/mlops-credit-risk:latest
```

In a second terminal, from the project folder, send the example application:

```bash
curl -s localhost:8000/predict \
  -H 'content-type: application/json' \
  -d @src/credit_risk/example.json
```

The answer, shortened:

```json
{
  "decision": "approve",
  "default_probability": 0.0818,
  "threshold": 0.1667,
  "model_version": "1",
  "reasons": [
    {"feature": "status", "value": "< 0 DM", "effect": 0.0262},
    {"feature": "number_credits", "value": "2-3", "effect": 0.0242}
  ]
}
```

The reasons are the answers that raised this applicant's risk the most. All fields are described at `http://localhost:8000/docs`. The API has no login and no encryption, so run it only on your own computer.

## How it is tested

- More than 380 automated tests run on every pull request.
- `make faults` puts twelve bugs into copies of the code, one at a time, and fails if the tests miss one. Seven of them are bugs that this project really had.
- CI deploys the image to a local Kubernetes cluster, replaces it, rolls it back, and checks the model on every replica each time.

## Results and limitations

On 200 test applicants the released model costs 0.670 per applicant. Sending everyone to review costs 0.700. With so few applicants the difference could be chance: the 95% interval of the saving goes from -0.175 to +0.215.

- The data is 1,000 German loans from 1973 to 1975. Do not use this model for real lending decisions.
- Because the test set is small, a new model that is only slightly better is often rejected.
- Good applicants under 26 are approved less often than older ones, at 0.81 of their rate. The pipeline trains against this gap and warns about it, but a warning does not block a release.
- Kubernetes was tested on a local cluster, not in the cloud.

All numbers are in the [results](RESULTS.md).

## Project structure

```text
src/credit_risk/   training, comparison, export, API, monitoring
scripts/           deployment, checks of the running image, planted bugs
tests/             automated tests
deploy/            Kubernetes template
params.yaml        all settings: costs, minimum checks, model options
```

## Documentation

- [Model card](MODEL_CARD.md): what the model is for, its data, fairness and limits
- [Results](RESULTS.md): all the measurements
- [Decisions](docs/decisions.md): the eight main design choices and their reasons
- [Runbook](docs/runbook.md): how to release, roll back and check for drift
- [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## License

The code is under the [MIT license](LICENSE). The data is [South German Credit](https://doi.org/10.24432/C5X89F) (CC BY 4.0). `make data` downloads it, and it is not stored in this repository.
