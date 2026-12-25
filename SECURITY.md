# Security policy

## Supported versions

Only the newest release is supported.

## Reporting a vulnerability

Report a vulnerability through GitHub private vulnerability reporting: open the [Security tab](https://github.com/MaryamHajishah/mlops-credit-risk/security) of this repository and choose "Report a vulnerability". Please do not open a public issue for it.

## Container image policy

- CI blocks any HIGH or CRITICAL vulnerability that has a fixed version.
- The fix is a rebuild with updated packages or a dependency bump.
- An exception is allowed only in `.trivyignore.yaml`, with a `statement` and an `expired_at` date at most 30 days ahead. Each exception links to a decision record.
- The base image is pinned by digest, and the image build applies Debian package updates (security fixes included) on top of it ([decision record 0001](docs/decisions/0001-apply-debian-updates-at-image-build.md)). The SBOM records what shipped.
- Dependabot proposes updates of the actions, the direct dependencies and the base images weekly, only for releases at least 7 days old.

## OpenSSF Scorecard

The first run on `main` was on 25 December 2026 ([run 51697991091](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51697991091)). These checks scored below 10:

| Check | First score | What it means here | Decision |
|---|---|---|---|
| CI-Tests | 9 | 9 of the last 10 merged pull requests were checked by CI | nothing to do: every pull request since [#6](https://github.com/MaryamHajishah/mlops-credit-risk/pull/6) passed the required checks |
| Vulnerabilities | 9 | one known vulnerability, in Pillow (see below) | wait for a fixed version |
| Branch-Protection | 4 | `main` takes no direct push and no force push, but no approval is needed | open: an approval needs a second person |
| Code-Review | 0 | no pull request was approved by a second person | open: the project has one maintainer |
| Maintained | 0 | the repository is younger than 90 days, which always gives 0 | nothing to do |
| SAST | 0 | no tool analysed the source code | CodeQL now runs on every pull request, on `main` and weekly ([codeql.yml](.github/workflows/codeql.yml)) |
| Fuzzing | 0 | no fuzz test | not done: the only input from outside is one JSON object that is checked field by field, and an empty fuzz test would only raise the score |
| CII-Best-Practices | 0 | no OpenSSF Best Practices badge | not done: the badge is a questionnaire about the project and changes nothing in the code |

## Known vulnerability without a fix

[GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) (medium): Pillow up to 13.0.0 can crash when `ImageMath` divides the pixels of a crafted image.

- It does not reach the service. Only matplotlib needs Pillow, matplotlib is in the `train` extra, and the image is built without that extra. The SBOM of [run 51697991038](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51697991038) (`main`, commit `65c58a4`) lists neither of them.
- It does not reach training either: this project draws one chart, opens no image and never uses `ImageMath`.
- It closes when Pillow publishes a fixed version and `uv.lock` has it. Dependabot may not propose it: Pillow is not a direct dependency, so far only direct ones were proposed here, and Dependabot's alerts and security updates are switched off. The weekly Scorecard run shows whether the finding is still there. `uv lock --upgrade-package pillow` takes the new version.
