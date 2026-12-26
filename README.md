# Releasing a model safely

A rejected credit model once appeared in this pipeline's release report. This demo makes one challenger lose and another win. Each time it checks that the exported model, the API and the audit all identify the same winner. The service recommends approval or review. It has no review queue and is unsuitable for lending.

You need [uv](https://docs.astral.sh/uv/), git and make:

```bash
git clone https://github.com/MaryamHajishah/mlops-credit-risk && cd mlops-credit-risk
make install demo
```

```text
2. A challenger, without the answer `status`, tries to replace it.
                     challenger: REFUSED                 winner: stays released
   version           v2                                  v1
   held-out cost     0.425                               0.275

   does not beat champion v1: saves -0.150 per applicant, in 0.01 of the resamples (needs 0.90)
   Export, manifest, audit and live API name the same winner. 120 of 120 live decisions match.

3. Another challenger, with every answer and not held back, tries the same.
                     before: REPLACED                    challenger: ACCEPTED
   version           v1                                  v3
   held-out cost     0.275                               0.167

   beats champion v1: saves +0.108 per applicant, in 1.00 of the resamples (needs 0.90)
   Export, manifest, audit and live API name the same winner. 120 of 120 live decisions match.
```

The applicants are made up. Nothing is downloaded except the Python packages, and the command fails if anything disagrees. `make faults` plants twelve faults, one at a time, and fails if the tests miss one. This project really had seven of them. The other five are new and attack the main claim.

[![CI](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MaryamHajishah/mlops-credit-risk/actions/workflows/ci.yml)

## How a model gets released

1. The data must match its fingerprint. A model type and a fairness penalty are chosen on 800 training rows.
2. The model must pass fixed [checks](params.yaml), then cost less than the model in use, on the same applicants.
3. If it is refused, the old files stay as they are, byte for byte.
4. The winner is opened again from its exported file. The release manifest, the audit and the summary in CI describe that file, never the last training run.
5. [CI](.github/workflows/ci.yml) builds, scans and tests an image with the winner inside, then signs and publishes it from `main`.

Plain `make train` is an experiment and releases nothing. Promotion, roll back and drift are in the [runbook](docs/runbook.md).

## Ask the released model

```bash
docker run --rm -p 127.0.0.1:8000:8000 ghcr.io/maryamhajishah/mlops-credit-risk:latest
```

In a second terminal, in this folder:

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d @src/credit_risk/example.json
```

For this made-up applicant, version 1 of the model answers `approve` with a default probability of 0.0818, under the threshold of 1/6. Its `model_run_id` is `f29262edbef64e3297861a7735b272b4`. An answer that the model never saw in training, such as the purpose `education`, goes to `review`.

**Keep it on your own computer.** It has no login, no rate limit and no encryption ([security](SECURITY.md)).

## What it is worth

Approving someone who does not repay costs 5, and reviewing a good applicant costs 1. On 200 held-out applicants the released model costs 134, and reviewing everyone 140.

That does not show that the model beats no model. Two more bad approvals would erase it, and the 95% interval of the saving per applicant goes from -0.175 to +0.215. Earlier versions used the same rows, and a review of a bad applicant is counted as free.

The data is 1,000 German loans from 1973 to 1975, with far more bad ones than in real life. The project is worth reading for its release process, not for its classifier.

## More

[Results](RESULTS.md) · [Model card](MODEL_CARD.md) · [Decisions](docs/decisions.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Code: [MIT](LICENSE). Data: [South German Credit](https://doi.org/10.24432/C5X89F), CC BY 4.0, downloaded by `make data` and not included.
