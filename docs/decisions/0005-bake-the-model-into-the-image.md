---
status: accepted
date: 2026-12-23
decision-makers: Maryam Hajishah
---

# Bake the model into the image

Recorded after the fact: the decision was made in commit `70ddd7f`.

## Context and Problem Statement

The serving container needs the champion model. It can carry the model, or fetch it from the registry when it starts. Which one?

## Considered Options

* Model baked into the image
* Loading from the registry at start-up

## Decision Outcome

Chosen option: "Model baked into the image", because one image tag is then one model, and a registry outage cannot stop a deployment.

### Consequences

* Good, because the image that was scanned and tested in CI contains the model that is served.
* Good, because the container needs no registry, no mount and no credentials for one.
* Bad, because a new champion needs a new image and a new deployment.
* Neutral, because the API can still load from a registry when `MODEL_URI` is an alias. It then checks the alias every 60 seconds.

### Confirmation

`make image smoke` runs the image without a registry, and the `image` job in CI does the same on every pull request. `test_an_exported_model_is_served_without_a_registry` in [test_serve.py](../../tests/test_serve.py).
