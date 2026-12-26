# Contributing

Coding agents also follow [AGENTS.md](AGENTS.md).

## Set-up

You need [uv](https://docs.astral.sh/uv/) and, for the image, Docker. Run `make install data`, or open the [dev container](.devcontainer/devcontainer.json) and run `make data`.

## Workflow

1. Create a branch from `main` for one change.
2. If it needs a decision, write that first.
3. Make the change, with its tests. Run `make lint` and `make test`.
4. Open a pull request with the template. `test`, `train` and `image` must pass.
5. A person squash-merges it. Nobody commits to `main` directly.

Commits and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), without trailers.

## When a decision is needed

When a choice changes how a model is trained, gated, promoted, stored or served, how the data or protected attributes are handled, the API contract, a held dependency, or the release and security process. Write it into [docs/decisions.md](docs/decisions.md), marked as proposed. The page holds at most eight: replace or merge one if it is full.

## Releases

A person does this:

1. In a pull request, move the `[Unreleased]` entries of the [changelog](CHANGELOG.md) to the new version and date, and set the version in `pyproject.toml`, `uv.lock` (`credit-risk`) and `src/credit_risk/serve.py`. An incompatible change to `/predict`, a metric name, a key of `params.yaml`, a `make` target or the model format raises the major version. A new capability or a new default model raises the minor one.
2. Merge it when the checks pass, and tag the merge commit `vX.Y.Z`.

After a merge that promotes a new model, add its row to "Released models" in [RESULTS.md](RESULTS.md). CI reminds you and does not fail. Everything that happens after a merge is in the [runbook](docs/runbook.md).

## Definition of Done

1. The change stays inside its stated scope.
2. All required checks pass.
3. Every behaviour change has a new or updated test.
4. README, model card and results are updated where behaviour or numbers changed.
5. Every new decision is in [docs/decisions.md](docs/decisions.md), and every notable change a changelog entry.
6. No secrets or personal data.
