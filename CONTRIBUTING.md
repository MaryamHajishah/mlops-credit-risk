# Contributing

The goals of the project are in [docs/standards.md](docs/standards.md). Coding agents also follow [AGENTS.md](AGENTS.md).

## Set-up

You need [uv](https://docs.astral.sh/uv/) and, for the image, Docker.

```bash
make install data
```

Or open the repository in the dev container ([.devcontainer/devcontainer.json](.devcontainer/devcontainer.json)). It installs uv and the locked dependencies. Then run `make data`.

## Workflow

1. Create a branch from `main`. One branch holds one change.
2. If the change needs a decision, write the record first (see below).
3. Make the change, with its tests.
4. Run `make lint` and `make test`.
5. Open a pull request and fill in the template. `test`, `train` and `image` must pass.
6. A person squash-merges it. Nobody commits to `main` directly ([record 0012](docs/decisions/0012-change-main-through-pull-requests.md)).

## Commit messages

Commits follow [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/), with no AI attribution and no co-author lines:

```text
fix: report a missing category by its column name
feat(serve): return the model version with each decision
```

Give the pull request a title in the same format. It becomes the commit title on `main` when the pull request has more than one commit.

## When a decision record is needed

Write a record when a choice is significant: it changes how a model is trained, gated, promoted, stored or served, how the data or protected attributes are handled, the API contract, a held dependency, or the release and security process. A fix that follows an existing decision needs none.

Copy the headings of a recent record in [docs/decisions/](docs/decisions/README.md), take the next number and start with `status: proposed`. The code comes after the record.

## Releases

A person does this:

1. In a pull request, move the `[Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) to the new version and date.
2. In the same pull request, set the version in `pyproject.toml`, the `credit-risk` entry of `uv.lock` and `src/credit_risk/serve.py`. [Record 0013](docs/decisions/0013-use-semver-changelog-and-conventional-commits.md) says which part to raise, and [record 0025](docs/decisions/0025-promise-stable-interfaces-from-1-0-0.md) which interfaces change only with a new major version. A test fails if these files and the changelog disagree.
3. Merge it when the checks pass.
4. Tag the merge commit `vX.Y.Z`.

CI compares each model with the one in the published image ([record 0026](docs/decisions/0026-restore-the-champion-from-the-released-image.md)). After a merge that promotes a new model, the next pull request is compared with that one, so it has to update the outcome in the release table of [RESULTS.md](RESULTS.md). If signing fails in the `image` job on `main`, the new image has no `latest` tag until the failed job is run again. Until then, `latest` is the image released before.

## Definition of Done

1. The change stays inside its stated scope.
2. All required checks pass.
3. Every behaviour change has a new or updated test.
4. README, model card and results are updated where behaviour or numbers changed.
5. Every new decision has a record, and every notable change a changelog entry.
6. No secrets, personal data or AI attribution.
