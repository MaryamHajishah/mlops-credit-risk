---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Pin and sign the supply chain

Recorded after the fact: the decision was made in commit `7689a18`.

## Context and Problem Statement

The build runs third-party actions and starts from third-party images. A tag can be moved to other code: that is how `tj-actions/changed-files` (March 2025) and `aquasecurity/trivy-action` (March 2026) leaked CI secrets. How are these inputs fixed, and how can anyone check what was published?

## Considered Options

* Actions pinned by commit SHA, base images by digest, updates after 7 days, signed provenance and SBOM
* Version tags

## Decision Outcome

Chosen option: "Actions pinned by commit SHA, base images by digest, updates after 7 days, signed provenance and SBOM", because a tag can be moved and a SHA or digest cannot. The 7 days give time for a hijacked release to be found.

### Consequences

* Good, because anyone can check that the image was built by this workflow from this repository.
* Good, because Dependabot proposes the new SHAs and digests every week, and does not delay security updates.
* Bad, because a normal fix waits 7 days.
* Neutral, because the runtime stage also installs Debian updates, so the digest alone does not describe the image ([record 0001](0001-apply-debian-updates-at-image-build.md)). The SBOM does.

### Confirmation

`make lint` runs zizmor, which fails on an unpinned action. For the published image: `gh attestation verify oci://ghcr.io/maryamhajishah/mlops-credit-risk:latest -R MaryamHajishah/mlops-credit-risk`.
