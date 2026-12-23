---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Apply Debian package updates when the image is built

## Context and Problem Statement

The `image` job scans the serving image with Trivy and fails on any HIGH or CRITICAL vulnerability that has a fixed version. On 10 December 2026, run [48646958734](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/48646958734) on `main` failed at that step with 9 HIGH and 0 CRITICAL findings. All of them are in Debian 13.8 packages of the pinned base image `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`. No Python package had a finding.

| Component | Packages in the image | Vulnerability | Fixed in |
|---|---|---|---|
| glibc | `libc-bin`, `libc6` | CVE-2026-136270 | `2.41-12+deb13u6` |
| OpenSSL | `libssl3t64`, `openssl`, `openssl-provider-legacy` | CVE-2026-107494, CVE-2026-124709 | `3.5.10-1~deb13u1` |
| zstd | `libzstd1` | CVE-2026-124851 | `1.5.7+dfsg-1+deb13u1` |

Debian has fixed versions for all of them, but on 10 December 2026 the upstream `python:3.12-slim` image had not been rebuilt: its digest was still the pinned one, built on 24 November 2026, so moving the pin could not fix this. Until the scan passes, no image is published. How does the image get Debian's security fixes when the upstream image has not caught up?

## Decision Drivers

* The gate stays as it is: a HIGH or CRITICAL vulnerability with a fixed version blocks the image.
* A fix that Debian has published should not wait for the upstream image to be rebuilt.
* The base images stay pinned by digest, and the interpreter stays pinned by `.python-version` and `uv.lock`.
* What shipped stays traceable through the SBOM and the signed build provenance.
* The model, the API, the training code and the tests stay as they are.

## Considered Options

* Apply Debian package updates at build
* Wait for the upstream rebuild, with time-boxed `.trivyignore.yaml` exceptions meanwhile
* Move to a hardened minimal base image
* Block only CRITICAL

## Decision Outcome

Chosen option: "Apply Debian package updates at build", because the fixed versions are already in Debian, so one `apt-get upgrade` layer in the runtime stage of the `Dockerfile` installs them at the next build, without weakening the gate or waiting for the upstream image.

### Consequences

* Good, because a fix that Debian has published reaches the image at the next build.
* Good, because the gate and the pinned digests stay as they are.
* Bad, because the image is no longer byte-identical from the digest alone: two builds of the same commit can contain different Debian packages. The SBOM and the signed provenance record what shipped.
* Bad, because the build needs the Debian package mirrors, and the updated packages add a layer to the image.
* Neutral, because option 3, a hardened minimal base image, is revisited before release 1.0.0.

### Confirmation

The CI image scan confirms the decision on every build. The step "Fail on a known vulnerability that an update would fix" in the `image` job fails while any HIGH or CRITICAL vulnerability with a fixed version is left in the image.

## Pros and Cons of the Options

### Apply Debian package updates at build

One `RUN apt-get update && apt-get upgrade` layer directly after the `FROM` line of the runtime stage. Both base image digests stay as they are.

* Good, because the fixed versions are already in Debian, so the next build installs them.
* Good, because it changes one stage of the `Dockerfile` and nothing in the model, the API, the training code or the tests.
* Neutral, because it applies every pending update from the image's Debian sources, security fixes and stable point-release updates alike: Debian ships some fixes only in point releases, and limiting the layer to security fixes would need a separate apt source list.
* Bad, because the digest no longer says exactly what is in the image. The SBOM and the provenance do.

### Wait for the upstream rebuild, with time-boxed `.trivyignore.yaml` exceptions meanwhile

* Good, because the base image digest keeps describing every Debian package in the image.
* Bad, because the fix depends on the upstream rebuild, and on 10 December 2026 the upstream digest was still the one built on 24 November 2026.
* Bad, because 9 HIGH findings that already have fixes would ship in the meantime, under exceptions that each need a `statement`, an `expired_at` at most 30 days ahead and a decision record.

### Move to a hardened minimal base image

* Good, because an image with fewer packages has fewer packages that can carry a vulnerability.
* Bad, because it is a larger change than this failure needs, and a new base image needs its own evaluation first.

### Block only CRITICAL

* Good, because `main` would pass at once: the scan found 0 CRITICAL.
* Bad, because it weakens the gate, and the 9 HIGH findings, which have fixes, would ship.
* Bad, because the README states that the published image has no fixable HIGH or CRITICAL vulnerability.

## More Information

* The failed run: <https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/48646958734>
* The policy this record supports: [SECURITY.md](../../SECURITY.md), section "Container image policy".
* The layer: runtime stage of the [Dockerfile](../../Dockerfile).
