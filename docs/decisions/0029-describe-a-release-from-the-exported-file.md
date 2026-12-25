---
status: accepted
date: 2026-12-25
decision-makers: project maintainer
---

# Describe a release from the exported file, and separate experiments from releases

This completes [record 0003](0003-promote-on-cost-with-a-paired-bootstrap.md) and [record 0026](0026-restore-the-champion-from-the-released-image.md), which stay accepted.

## Context and Problem Statement

In version 1.1.0 a refused model could appear in the report about the released one. On the real data, `make pipeline`, `make train` and `make pipeline` again left a champion with a held-out cost of 0.570. `make audit` then printed 0.670 for "the released model": it had fitted the refused recipe again. The two disagree on 12 of the 200 applicants. The summary of CI and the check of RESULTS.md also read the last run, whoever had won. And `make train`, meant for trying things out, could replace the champion. What may describe a release?

## Considered Options

* Only the exported file, opened and scored again, with a manifest beside it
* The last run in the log, after a check that it won
* Only making `make train` harmless

## Decision Outcome

Chosen option: "Only the exported file, opened and scored again, with a manifest beside it", because it is the thing that is shipped, and no other source can then disagree with it.

* `open_model` and `decide` in [registry.py](../../src/credit_risk/registry.py) are the only way to open a stored model and to decide with it. Promotion, export, manifest, audit, drift report and API use them.
* `make export` writes `dist/manifest.json`, outside the model folder: outcome, reason, incumbent, challenger and winner, each with its run, files, exact threshold and held-out decisions, and the identity of the held-out rows.
* The recipe and its out-of-fold figures are stored inside each model. For a model from before 2.0.0 the manifest says "unavailable". Nothing is borrowed from a challenger.
* Plain training is an experiment: it is logged, and neither registered nor compared. Only `--selection` or an explicit `--promote` can move the champion.
* The export is complete and checked before it replaces the earlier one. Name and alias come from `params.yaml` everywhere.
* RESULTS.md keeps a record of past releases, and no longer the outcome of the latest comparison.

The second option leaves two sources for one fact. The third would hide the fault: a champion promoted on purpose would still be described by the next refused model.

### Consequences

* Good, because every report about a release is about the same bytes.
* Bad, because `make train` no longer changes the registry, and `/predict` gets new fields ([record 0031](0031-refuse-or-refer-what-the-model-cannot-judge.md)). This needs version 2.0.0.
* Bad, because the released model of 1.0.0 has no recipe inside, so its out-of-fold figures stay unavailable until another model replaces it.

### Confirmation

[test_release.py](../../tests/test_release.py) compares export, manifest, audit, summary and API after a first release, a failed gate, a tie, a weaker and a stronger challenger, a roll back, and another recipe that was promoted by hand before a refusal. [test_release_contracts.py](../../tests/test_release_contracts.py) has the tests of the outside review that found the fault. `make demo` shows it on made-up data.
