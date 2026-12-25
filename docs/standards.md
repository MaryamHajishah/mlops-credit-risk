# Standards and goals

"Done" here means ten goals, each tied to a published standard. The standards guide the project. Nothing here has been certified or audited against them.

## Goals

| Goal | Done when | Status and evidence |
|---|---|---|
| G1 Change control | every change reaches `main` through a pull request with green required checks | met since pull request [#6](https://github.com/MaryamHajishah/mlops-credit-risk/pull/6) ([record 0012](decisions/0012-change-main-through-pull-requests.md)). Before it, three commits were pushed directly and pull request [#2](https://github.com/MaryamHajishah/mlops-credit-risk/pull/2) was merged with a failing `image` check |
| G2 Build integrity | the published image has signed provenance and a signed list of its packages, no fixable HIGH or CRITICAL vulnerability, and every action is pinned | met since 23 December 2026, last checked in run [51718394501](https://github.com/MaryamHajishah/mlops-credit-risk/actions/runs/51718394501) ([SECURITY.md](../SECURITY.md)) |
| G3 Reproducibility | a clean CI run gives the numbers in RESULTS.md, and a dev container rebuilds the environment | **partly met.** CI compares the tables marked `make pipeline` ([check_results.py](../scripts/check_results.py)). The other figures are measured by hand, and CI does not build the dev container |
| G4 Data correctness | provenance, sampling and codebook are documented and checked, and no analysis uses an attribute the data cannot recover | met ([datasheet](datasheet.md), [test_data.py](../tests/test_data.py)) |
| G5 Model quality and fairness | the model passes the `gates` and the `promotion` rule in [params.yaml](../params.yaml), is chosen without the held-out rows, and every approval ratio below 0.80 is published | met, with open points: the target of 0.80 by age is not shown to be met, the predicted risk of three groups does not fit, the held-out saving is weak evidence, those rows were seen before, the choice of the penalty is not stable, and the released threshold is not worth using if a review costs little or bad loans are rare ([model card](../MODEL_CARD.md#fairness), [results](../RESULTS.md)) |
| G6 Transparency | every decision returns reasons, the model never refuses anyone on its own, and the documents agree with the code | met again in 2.0.0. **Not met in 1.1.0**: the audit and the summary of CI could describe a refused model as the released one, and nothing noticed. Now both read the exported file ([test_release.py](../tests/test_release.py)), and CI compares the tables marked `make pipeline`, the version numbers, and the roll back and `docker run` commands. A person checks the rest |
| G7 ML production readiness | the ML Test Score is above 2 in every section, and nothing is simulated | **not met**: the score is 2.0. 10 of the 28 tests are not done and 3 are not applicable ([assessment](ml-test-score.md)) |
| G8 Service security | each OWASP API risk has an assessment and a decision, and the deployment passes the Restricted profile | met as defined, which does not make the API safe to expose: 3 risks are not met and 4 are partly met ([assessment](api-security.md)) |
| G9 Decision traceability | every significant decision has a record, and every release a tag and a changelog entry | met from v0.3.0 to v1.1.0 ([records](decisions/README.md)). Versions 0.1.0 and 0.2.0 were never tagged, and 1.1.1 was never released. 2.0.0 gets its tag after the merge |
| G10 Resource budget | builds, tests and training run on free tiers | met ([ci.yml](../.github/workflows/ci.yml)) |

## Standards used

| Part | Standard |
|---|---|
| Quality goals | ISO/IEC 25010:2023 and 25059:2023 |
| ML lifecycle and readiness | CRISP-ML(Q), The ML Test Score |
| Data and model documents | ISO/IEC 5259-1 and 5259-2:2024, Datasheets for Datasets, Model Cards |
| Decisions, versions, history | MADR 4.0.0, SemVer 2.0.0, Keep a Changelog 1.1.0, Conventional Commits 1.0.0 |
| Build integrity | SLSA Build Level 2, OpenSSF Scorecard |
| API and Kubernetes | OWASP API Security Top 10 2023, Pod Security Standards (Restricted) |
| Credit regulation | EU AI Act Annex III 5(b), Directive (EU) 2023/2225, GDPR Art. 22 ([map](../MODEL_CARD.md#regulation)) |
