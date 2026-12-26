# Security policy

Only the newest release is supported. Report a vulnerability in the [Security tab](https://github.com/MaryamHajishah/mlops-credit-risk/security) with "Report a vulnerability", not in a public issue.

## Do not expose the service

The API answers everyone who can reach its port. It has no login, no rate limit and no encryption, and `/metrics` and `/docs` are on the same port as `/predict`. Put a gateway that adds these in front of it. This repository does not contain one.

The service checks what it is sent, and not who sends it. It refuses unknown fields, protected attributes, wrong types and bodies over 16 KiB, and its errors never repeat a value. Nothing notices someone who tries many variants until one is approved.

### Prediction log

`PREDICTION_LOG` is off by default. When it is on, each line has the 17 answers of one applicant with the decision, the reasons and the time. Only the user that runs the service can read a new file. The log is not encrypted or rotated, and nothing deletes old lines, so settle that before you switch it on.

## Container image policy

- CI blocks any HIGH or CRITICAL vulnerability that has a fixed version. The fix is a rebuild or a dependency update.
- An exception is allowed only in `.trivyignore.yaml`, with a `statement`, an `expired_at` date at most 30 days ahead and an entry in the [decisions](docs/decisions.md).
- The base image is pinned by digest, and the build then installs Debian updates, so two builds of one commit can differ. The signed package list (SBOM) records what shipped.
- Every action is pinned to a full commit SHA, because a tag can be moved to other code.
- Dependabot proposes updates weekly, only for releases at least 7 days old. Its alerts and security updates are on, and security updates do not wait 7 days.
- CodeQL searches the code for security problems. It blocks nothing: a person reads the findings.

Anyone can check that the released image was built by this repository:

```bash
gh attestation verify oci://ghcr.io/maryamhajishah/mlops-credit-risk:latest -R MaryamHajishah/mlops-credit-risk
```

## OpenSSF Scorecard

Checks below 10 in the first run on `main` ([25 December 2026](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51697991091)):

| Check | Score | Reason and decision |
|---|---|---|
| CI-Tests | 9 | 9 of the last 10 merged pull requests were checked by CI. Nothing to do |
| Vulnerabilities | 9 | Pillow, see below |
| Branch-Protection | 4 | open: no approval is needed, because that takes a second person |
| Code-Review | 0 | open: the project has one maintainer |
| Maintained | 0 | the repository is younger than 90 days |
| SAST | 0 | CodeQL was added since |
| Fuzzing | 0 | not done: the only outside input is one JSON object, checked field by field |
| CII-Best-Practices | 0 | not done: the badge changes nothing in the code |

## Known vulnerability without a fix

[GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) (medium): Pillow up to 13.0.0 can crash on a crafted image. It is an open Dependabot alert.

- It is not in the image: only matplotlib needs Pillow, and the image is built without the `train` extra. Training draws one chart and opens no image.
- It closes when a fixed version is in `uv.lock`: `uv lock --upgrade-package pillow`.
