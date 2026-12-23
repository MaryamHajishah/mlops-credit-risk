# Security policy

## Supported versions

Only the latest version is supported: the newest release or, until the first release, the newest image published from `main`.

## Reporting a vulnerability

Report a vulnerability through GitHub private vulnerability reporting: open the [Security tab](https://github.com/MaryamHajishah/mlops-credit-risk/security) of this repository and choose "Report a vulnerability". Please do not open a public issue for it.

## Container image policy

- CI blocks any HIGH or CRITICAL vulnerability that has a fixed version.
- The fix is a rebuild with updated packages or a dependency bump.
- An exception is allowed only in `.trivyignore.yaml`, with a `statement` and an `expired_at` date at most 30 days ahead. Each exception links to a decision record.
- The base image is pinned by digest, and the image build applies Debian package updates (security fixes included) on top of it ([decision record 0001](docs/decisions/0001-apply-debian-updates-at-image-build.md)). The SBOM records what shipped.
- Dependabot proposes updates weekly, only for releases at least 7 days old.
