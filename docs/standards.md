# Standards and goals

"Done" here means ten goals, each tied to a published standard.

## Standards used

| Part | Standard | Taken from it |
|---|---|---|
| Quality goals | ISO/IEC 25010:2023 and ISO/IEC 25059:2023 (AI systems) | the vocabulary of the goals |
| ML lifecycle | CRISP-ML(Q), Studer et al. 2021 | phases, each with quality assurance |
| ML production readiness | The ML Test Score, Breck et al. 2017 | 28 tests in four sections |
| Data quality | ISO/IEC 5259-1 and 5259-2:2024, Datasheets for Datasets (Gebru et al.) | provenance, sampling and codebook, documented and checked |
| Model documentation | Model Cards (Mitchell et al. 2019) | intended use, performance, limits, fairness |
| Decision records | MADR 4.0.0 | one short record per significant decision |
| Change control | pull requests into a protected `main` (GitHub ruleset) | no direct pushes, required checks |
| Versions and history | SemVer 2.0.0, Keep a Changelog 1.1.0, Conventional Commits 1.0.0 | version meaning, changelog, commit messages |
| Build integrity | SLSA Build Level 2 through GitHub artifact attestations, OpenSSF Scorecard checks | signed provenance, pinned dependencies, least privilege |
| Vulnerabilities | the policy in [SECURITY.md](../SECURITY.md) | no known fixable HIGH or CRITICAL ships |
| API security | OWASP API Security Top 10 2023 | a threat checklist |
| Kubernetes workload | Pod Security Standards, Restricted profile | non-root, no privilege escalation, capabilities dropped |
| Instructions for coding agents | AGENTS.md | one rule file every agent reads |
| Credit regulation | EU AI Act Annex III 5(b), Directive (EU) 2023/2225, GDPR Art. 22 | the map in [MODEL_CARD.md](../MODEL_CARD.md#regulation) |

These standards guide the project. Nothing here has been certified or audited against them.

## Goals

| Goal | Quality characteristic | Done when | Evidence | Status |
|---|---|---|---|---|
| G1 Change control | maintainability | every change reaches `main` through a pull request with green required checks | the `protect-main` ruleset, [record 0012](decisions/0012-change-main-through-pull-requests.md) | met since pull request [#6](https://github.com/MaryamHajishah/mlops-credit-risk/pull/6). Before it, the first three commits were pushed directly and pull request [#2](https://github.com/MaryamHajishah/mlops-credit-risk/pull/2) was merged with a failing `image` check |
| G2 Build integrity | security, integrity | the published image has signed SLSA provenance and a signed SBOM that `gh attestation verify` accepts, no fixable HIGH or CRITICAL vulnerability, and every action is pinned by SHA | the `image` job in [ci.yml](../.github/workflows/ci.yml), [record 0011](decisions/0011-pin-and-sign-the-supply-chain.md) | met since 23 December 2026 (run [51214488883](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51214488883), commit `bfe24b6`) |
| G3 Reproducibility | reliability | a clean CI run gives the numbers in RESULTS.md from the same data hash and lockfile, and a dev container rebuilds the development environment | [RESULTS.md](../RESULTS.md), the job summary of `train`, `sha256` in [params.yaml](../params.yaml), [uv.lock](../uv.lock), [devcontainer.json](../.devcontainer/devcontainer.json) | partly met: the dev container is new in 0.3.0, and a check of RESULTS.md against CI is not automated |
| G4 Data correctness | functional correctness | provenance, sampling and codebook are documented and checked against the dataset maintainers' correction, and no analysis uses an attribute the data cannot recover | the [datasheet](datasheet.md), the code-table and hash tests in [test_data.py](../tests/test_data.py), `test_the_audit_has_no_sex_group` in [test_evaluate.py](../tests/test_evaluate.py), records [0017](decisions/0017-use-the-south-german-credit-release.md) and [0018](decisions/0018-audit-only-groups-the-data-can-recover.md) | met from version 0.4.0 |
| G5 Model quality and fairness | functional correctness, robustness | ROC AUC is at least 0.70, Brier skill at least 0.10, cost is below the no-model policy, and promotion needs bootstrap confidence 0.90 or more; the model is chosen without the held-out rows; training looks for a fairer model of equal cost, and every approval ratio below 0.80 for a valid group is published as a warning | `selection`, `gates`, `fairness` and `promotion` in [params.yaml](../params.yaml), [RESULTS.md](../RESULTS.md), [MODEL_CARD.md](../MODEL_CARD.md#fairness), [test_select.py](../tests/test_select.py), [test_penalty.py](../tests/test_penalty.py), records [0018](decisions/0018-audit-only-groups-the-data-can-recover.md), [0019](decisions/0019-choose-the-candidate-by-cross-validation.md) and [0021](decisions/0021-train-for-equal-opportunity-by-age.md) | met from version 0.5.0, with open points: the approval ratio by age is 0.750 among all applicants and 0.807 among good ones, the risk of applicants under 26 is underestimated, and the held-out cost of 0.670 passes the gate by 0.030. The held-out rows were already seen by earlier versions |
| G6 Transparency and intervenability | transparency, intervenability | every decision returns reasons by the method in its record, the model never refuses anyone on its own, and the documents agree with the code | [record 0020](decisions/0020-give-reasons-against-the-average-applicant.md), [test_serve.py](../tests/test_serve.py), [test_explain.py](../tests/test_explain.py) | met from version 0.5.0. No test checks that the documents agree with the code: a person does |
| G7 ML production readiness | all, through the ML Test Score | the ML Test Score is above 2 in every section; a test that needs production labels is marked not applicable, never simulated | none yet | not assessed yet |
| G8 Service security | security | each OWASP API Top 10 2023 risk has an assessment and a decision, and the Kubernetes deployment passes the Restricted profile in enforce mode | none yet | not assessed yet |
| G9 Decision traceability | maintainability | every significant decision has a record, and every release has a SemVer tag and a changelog entry | [decision records](decisions/README.md), [CHANGELOG.md](../CHANGELOG.md) | met since v0.3.0: v0.3.0 and v0.4.0 are tagged. Versions 0.1.0 and 0.2.0 were never tagged |
| G10 Resource budget | performance efficiency | builds, tests and training run on free tiers (GitHub Actions, Codespaces) | `ubuntu-latest` runners in [ci.yml](../.github/workflows/ci.yml), [devcontainer.json](../.devcontainer/devcontainer.json) | met |
