"""Documents that repeat a number or a version from somewhere else."""

import json
import re
import sys
import tomllib

import pytest

from conftest import ROOT
from credit_risk.serve import app

sys.path.insert(0, str(ROOT / "scripts"))
import check_results  # noqa: E402

COSTS = {"cost": 0.55812, "difference": 0.0096, "standard_error": 0.0221}
CHOICE = {
    "chosen": "logistic_regression",
    "candidates": [{"candidate": "logistic_regression", **COSTS, "chosen": True}],
    "penalties": [
        {"penalty": 0.3, **COSTS, "roc_auc": 0.767, "ratio": 0.75, "ratio_if_good": None, "chosen": True}
    ],
}
GROUP = {
    "attribute": "age",
    "group": "under 26",
    "n": 146,
    "approval_rate": 0.3171,
    "ratio": 0.7499,
    "n_good": 49,
    "approval_rate_if_good": 0.428,
    "ratio_if_good": None,
    "n_bad": 63,
    "approval_rate_if_bad": 0.1714,
    "predicted_risk": 0.342,
    "bad_rate": 0.432,
    "standard_errors": 2.2925,
}
HELD_OUT = {"cost": 0.67, "rows": 200, "reviewed": 116, "bad": 60, "bad_approved": 13}
RUN = {
    "model": "logistic_regression",
    "run_id": "b" * 32,
    "penalty": 0.3,
    "roc_auc": 0.7361,
    "brier_skill": 0.1479,
    **HELD_OUT,
    "saving_over_no_model": {
        "training": {"saving": 0.14275, "low": 0.0641, "high": 0.2168, "confidence": 0.9998},
        "held_out": {"saving": 0.03, "low": -0.175, "high": 0.215, "confidence": 0.619},
    },
    "development": {
        "fairness": [GROUP],
        "fairness_warnings": [],
        "calibration_warnings": ["age under 26: observed bad rate 0.432 is 2.29 standard errors above"],
    },
}
RESULTS = f"""# Results

## Model choice (`make pipeline`)

Text, and then the table.

| Candidate | Cost | Difference | Standard error | Chosen |
|---|---|---|---|---|
| Logistic regression | 0.558 | 0.010 | 0.022 | yes |

## Penalty choice (`make pipeline`)

| Penalty | Cost | Difference | Standard error | ROC AUC | Ratio by age | Ratio among good | Chosen |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.558 | 0.010 | 0.022 | 0.767 | 0.750 | too small | yes |

| Another table | that is not compared |
|---|---|
| 0.3 | 9 |

## Challenger on the held-out rows (`make pipeline`)

| Recipe | ROC AUC | Brier skill | Cost | Sent to review | Bad approved |
|---|---|---|---|---|---|
| Logistic regression, penalty 0.3 | 0.736 | 0.148 | 0.670 | 116 of 200 | 13 of 60 |

## Saving over no model (`make pipeline`)

| Rows | Saving | Low | High | Resamples with a saving |
|---|---|---|---|---|
| Training rows, out of fold | 0.143 | 0.064 | 0.217 | >0.99 |
| Held-out rows | 0.030 | -0.175 | 0.215 | 0.62 |

## Decisions by group (`make pipeline`)

| Group | Size | Approved | Ratio | Good | Good approved | Ratio among good | Bad | Bad approved |
|---|---|---|---|---|---|---|---|---|
| Age under 26 | 146 | 0.317 | 0.750 | 49 | 0.428 | too small | 63 | 0.171 |

## Calibration by group (`make pipeline`)

| Group | Size | Predicted | Observed | Standard errors | Warning |
|---|---|---|---|---|---|
| Age under 26 | 146 | 0.342 | 0.432 | 2.29 | yes |

## Released models

| Version | Run | Files | Held-out cost | Sent to review | Bad approved |
|---|---|---|---|---|---|
| v3 | `{"a" * 32}` | `{"c" * 16}` | 0.700 | 140 of 200 | 0 of 60 |

## Next
"""


def model(version, run: str, files: str, **held_out) -> dict:
    return {
        "version": version,
        "run_id": run * 32,
        "artifact_sha256": files * 64,
        "threshold": 1 / 6,
        "held_out": HELD_OUT | held_out,
        "development": RUN["development"],
    }


REFUSED = {
    "outcome": "refused",
    "reason": "does not beat champion v3",
    "incumbent": model("3", "a", "c", cost=0.7, reviewed=140, bad_approved=0),
    "challenger": model("4", "b", "d"),
    "winner": model("3", "a", "c", cost=0.7, reviewed=140, bad_approved=0),
}


def test_results_that_match_the_run_pass():
    assert check_results.problems(RESULTS, CHOICE, [RUN]) == []
    assert check_results.problems(RESULTS, CHOICE, [RUN], REFUSED) == []


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("| 0.558 | 0.010 | 0.022 | yes", "| 0.559 | 0.010 | 0.022 | yes", "Model choice: .*'0.559' there"),
        ("| 0.670 |", "| 0.671 |", "held-out rows: .*'0.671' there"),
        ("| 0.670 |", "| 0.67 |", "held-out rows: .*'0.67' there, '0.670' here"),
        ("| 0.670 |", "| 1 |", "held-out rows: .*'1' there"),  # as many digits as the document likes
        ("| 0.215 | 0.62 |", "| 0.215 | 0.99 |", "no model: .*'0.99' there"),
        ("| 0.217 | >0.99 |", "| 0.217 | 1.00 |", "no model: .*'1.00' there"),  # not every resample saved
        ("| Held-out rows |", "| Other rows |", "'Held-out rows' is not in RESULTS.md"),
        ("| Held-out rows |", "| Other rows |", "'Other rows' is only in RESULTS.md"),
        ("| 0.767 |", "|  |", "Penalty choice: .*'' there"),
        ("too small | yes", "0.800 | yes", "Penalty choice: .*'0.800' there"),
        ("| 146 | 0.317", "| 147 | 0.317", "group: .*'147' there"),
        ("| 2.29 |", "| 2.28 |", "Calibration by group: .*'2.28' there"),
        ("| 2.29 | yes |", "| 2.29 | |", "Calibration by group: .*'yes' here"),
        ("too small | 63 | 0.171 |", "too small | 63 |", "8 cells, not 9"),
        ("| Age under 26 | 146 | 0.317", "| Age under 25 | 146 | 0.317", "'Age under 26' is not in"),
        ("| ROC AUC | Brier skill | Cost |", "| Cost | Brier skill | ROC AUC |", "the header is"),
        ("| Good | Good approved |", "| Good approved | Good |", "the header is"),
        ("| 0.700 | 140 of 200 |", "| 0.670 | 140 of 200 |", "Released models: .*'0.670' there"),
        ("| 0.700 | 140 of 200 |", "| 0.700 | 116 of 200 |", "Released models: .*'116 of 200' there"),
    ],
)
def test_a_changed_or_missing_number_is_a_problem(old, new, problem):
    assert RESULTS.count(old) == 1
    found = check_results.problems(RESULTS.replace(old, new), CHOICE, [RUN], REFUSED)
    assert re.search(problem, "\n".join(found))


def test_a_missing_table_or_an_empty_run_is_a_failure():
    with pytest.raises(ValueError, match="no section 'Challenger on the held-out rows'"):
        check_results.problems(RESULTS.replace("## Challenger", "## Launch"), CHOICE, [RUN])
    with pytest.raises(ValueError, match="no table"):
        check_results.problems(
            RESULTS.replace("| Recipe |", "Recipe |").replace("\n|---|---|---|---|---|---|\n| L", "\nL"),
            CHOICE,
            [RUN],
        )
    assert check_results.problems(RESULTS, CHOICE, []) == ["the pipeline produced no run"]


def test_the_penalty_table_belongs_to_the_logistic_regression():
    """A missing search is an error for it, and is right for boosting, if the document says so."""
    with pytest.raises(ValueError, match="no penalty rows"):
        check_results.problems(RESULTS, CHOICE | {"penalties": []}, [RUN])
    boosting = CHOICE | {"chosen": "gradient_boosting", "penalties": []}
    (problem,) = check_results.problems(RESULTS, boosting, [RUN])
    assert "must say that it does not apply to gradient_boosting" in problem
    start, end = check_results.table_in(RESULTS, "Penalty choice")
    second = RESULTS.index("| Another table"), RESULTS.index("## Challenger")
    text = RESULTS[:start] + "Not applicable.\n\n" + RESULTS[second[1] :]
    assert end < second[0] and check_results.problems(text, boosting, [RUN]) == []


def test_a_release_that_is_not_in_the_document_yet_is_a_note_and_no_failure():
    """The first run after a merge cannot be in the document it is compared with."""
    promoted = REFUSED | {"outcome": "promoted", "winner": REFUSED["challenger"]}
    assert check_results.problems(RESULTS, CHOICE, [RUN], promoted) == []
    assert check_results.notes(RESULTS, REFUSED) == []
    assert "no row for v4 yet" in check_results.notes(RESULTS, promoted)[0]


def test_the_tables_can_be_written_from_a_run():
    other = RUN | {"cost": 0.5, "roc_auc": 0.8}
    text = check_results.write(RESULTS, CHOICE, other)
    assert "| 0.800 | 0.148 | 0.500 |" in text and check_results.problems(text, CHOICE, [other]) == []
    assert "| 0.3 | 9 |" in text and "| v3 |" in text  # neither the notes nor the record of releases move
    assert check_results.write(text, CHOICE, RUN) == RESULTS


def test_the_summary_keeps_the_refused_model_and_the_winner_apart():
    shown = check_results.summary(CHOICE, [RUN], REFUSED)
    release, challenger = shown.split("## The recipe of the challenger")
    assert "|| incumbent | challenger | winner |" in release.replace("|  |", "||")
    assert "| held-out cost | 0.700 | 0.670 | 0.700 |" in release
    assert f"| training run | `{'a' * 32}` | `{'b' * 32}` | `{'a' * 32}` |" in release
    assert "They are not claimed for the winner" in challenger and f"`{'b' * 32}`" in challenger
    assert "**Warning:** age under 26" in challenger and "**Warning:**" not in release


def test_the_command_checks_writes_and_summarises(tmp_path, capsys):
    names = ("RESULTS.md", "selection.json", "runs.jsonl", "manifest.json")
    paths = [tmp_path / name for name in names]
    for path, text in zip(paths, (RESULTS, *map(json.dumps, (CHOICE, RUN, REFUSED))), strict=True):
        path.write_text(text)
    check_results.main(*paths)
    shown = capsys.readouterr().out
    assert "ok    Challenger on the held-out rows: 1 rows" in shown and "v3 matches" in shown
    paths[0].write_text(RESULTS.replace("0.736", "0.746"))
    with pytest.raises(SystemExit, match="does not match"):
        check_results.main(*paths)
    check_results.main(*paths, action="write")
    assert paths[0].read_text() == RESULTS
    check_results.main(*paths, action="summary")
    assert "## Release: refused" in capsys.readouterr().out


def test_every_file_has_the_same_version():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    newest = re.search(r"^## \[(\d[^]]*)\] - \d{4}-\d\d-\d\d$", (ROOT / "CHANGELOG.md").read_text(), re.M)
    versions = {
        "pyproject.toml": tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"],
        "uv.lock": next(p["version"] for p in lock if p["name"] == "credit-risk"),
        "serve.py": app.version,
        "CHANGELOG.md": newest[1],
    }
    assert len(set(versions.values())) == 1, versions


def test_the_ml_test_score_adds_up():
    """28 tests, points that fit the verdict, and the sums and the final score of the summary table."""
    text = (ROOT / "docs" / "ml-test-score.md").read_text()
    points = {"automated": "1", "by hand": "0.5", "not done": "0", "not applicable": ""}
    rows = re.findall(
        r"^\| (Data|Model|Infra|Monitor) (\d): [^|]+\| ([^|]+) \| ([\d.]*) ?\| .+\|$", text, re.M
    )
    assert [(s, int(n)) for s, n, *_ in rows] == [
        (section, n) for section in ("Data", "Model", "Infra", "Monitor") for n in range(1, 8)
    ]
    assert all(points[verdict] == given for _, _, verdict, given in rows)
    sums = [
        sum(float(p or 0) for s, *_, p in rows if s == part) for part in ("Data", "Model", "Infra", "Monitor")
    ]
    summary = text.split("## Result", 1)[1].split("\n## ", 1)[0]
    shown = [float(x) for x in re.findall(r"^\| [^|]+ \| \**([\d.]+)\** \|$", summary, re.M)]
    assert shown == [*sums, min(sums)]
