---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Restore the champion in CI from the released image

This completes [record 0004](0004-track-and-register-models-in-mlflow.md) and [record 0005](0005-bake-the-model-into-the-image.md), which stay accepted.

## Context and Problem Statement

The registry in CI is a new, empty file in every run. So the model that CI trained was always "the first model to pass the gates", and it was published without a comparison with the model it replaced. The promotion rule of [record 0003](0003-promote-on-cost-with-a-paired-bootstrap.md) worked in the tests and on a laptop, and not where the image is made. Where does CI get the current champion from?

## Considered Options

* The published image
* A tracking server that is always on
* The model as a file on each GitHub release
* An empty registry, as before

## Decision Outcome

Chosen option: "The published image", because it is free, signed and already there, and it is by definition the model that is released.

* CI resolves the digest of the tag `latest` and uses only that digest afterwards.
* Before anything is taken from the image, its signed provenance is verified: this repository, the workflow `ci.yml` and the ref `refs/heads/main`.
* `/app/model` is copied out of a container that is created and never started.
* The model is loaded with the allow-list of [record 0007](0007-store-models-as-skops-files.md) and registered as the champion, with its own name, version and run ID. The pipeline then runs as before.
* If the challenger is refused, the next image gets the released model, byte for byte. If it is promoted, it gets the next version number. CI checks both.
* Only one case starts without a champion: `promotion.registered_model` in `params.yaml` differs from the name in the image. That is how this project marks a model with other inputs. The signature and the model are checked in this case too.
* Every other problem stops the run. A missing image, a bad signature or an unreadable model is never "no champion yet".
* `make pipeline` on a laptop does not change. It uses the local registry, and the first run there has no champion.

Why the other options were refused:

* A tracking server has to be paid for, protected and kept running for one comparison per change.
* A release is made by a person after the image is published, so its file can be older than the model that is released. It would also need its own signature.
* An empty registry makes the main promise of the project untrue.

### Consequences

* Good, because a new model reaches the image only if it beats the one that is released.
* Good, because the version of the served model changes when the model changes, and only then.
* Good, because the job stays read-only: it reads a public image and its attestations.
* Bad, because CI now needs the registry and the attestation service of GitHub. If one of them is down, no pull request passes.
* Good, because the tag `latest` moves only after both signatures exist. A run that starts in the meantime, or after a failed signing, finds the image that was released before.
* Bad, because if signing fails, the new image has no `latest` tag until the failed job is run again.
* Neutral, because a run on `main` moves `latest` only while its commit is the newest one there. So an old run that is started again cannot move the tag back. If a newer commit is there, that commit's own run moves the tag.
* Bad, because a copy of this repository has no image of its own, so its CI stops until it has one.
* Bad, because the first pull request after a promotion has to update the outcome in RESULTS.md: it is then compared with the new model.
* Bad, because a champion saved with scikit-learn 1.7 is loaded again after an upgrade of scikit-learn. [Record 0016](0016-move-to-a-newer-scikit-learn.md) has to settle that.
* Bad, because a model trained by hand with `--model` skips the search for a fairer version. It can be cheaper and could then beat the champion in a local registry. CI does not use that option. This is a known gap and does not change here.
* Neutral, because the model released with 1.0.0 was itself never compared. Against the same model without the penalty it has a confidence of 0.01 ([RESULTS.md](../../RESULTS.md)). It stays, as the starting point.

### Confirmation

[test_restore.py](../../tests/test_restore.py) has a test for each way to fail: a missing or unreadable model, a type outside the allow-list, a bad signature, a missing image and a registry error. It also tests the changed name, the same bytes after a refusal and the new version after a promotion. The job `train` in [ci.yml](../../.github/workflows/ci.yml) prints the digest and the decision.
