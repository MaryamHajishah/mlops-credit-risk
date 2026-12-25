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
    "predicted_risk": 0.342,
    "bad_rate": 0.432,
    "standard_errors": 2.2925,
}
RUN = {
    "model": "logistic_regression",
    "penalty": 0.3,
    "roc_auc": 0.7361,
    "brier_skill": 0.1479,
    "cost": 0.67,
    "registered": True,
    "promoted": True,
    "reason": "first to pass",
    "saving_over_no_model": {
        "training": {"saving": 0.14275, "low": 0.0641, "high": 0.2168, "confidence": 0.9998},
        "held_out": {"saving": 0.03, "low": -0.175, "high": 0.215, "confidence": 0.619},
    },
    "fairness": [GROUP],
    "calibration_warnings": ["age under 26: observed bad rate 0.432 is 2.29 standard errors above"],
}
RESULTS = """# Results

## Model choice (`make pipeline`)

Text, and then the table.

| Candidate | Cost | Difference | Standard error | Chosen |
|---|---|---|---|---|
| Logistic regression | 0.558 | 0.010 | 0.022 | yes |

## Penalty choice (`make pipeline`)

| Penalty | Cost | Difference | Standard error | ROC AUC | Ratio | If good | Chosen |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.558 | 0.010 | 0.022 | 0.767 | 0.750 | too small | yes |

| Another table | that is not compared |
|---|---|
| 0.3 | 9 |

## Release (`make pipeline`)

| Model | ROC AUC | Brier skill | Cost | Outcome |
|---|---|---|---|---|
| Logistic regression, penalty 0.3 | 0.736 | 0.148 | 0.670 | registered, promoted: first to pass |

## Evidence for the cost gate (`make pipeline`)

| Rows | Saving | Low | High | Confidence |
|---|---|---|---|---|
| Training rows, out of fold | 0.143 | 0.064 | 0.217 | 0.9998 |
| Held-out rows | 0.030 | -0.175 | 0.215 | 0.62 |

## Approval and calibration by group (`make pipeline`)

| Group | Size | Rate | Ratio | Good | Rate | Ratio | Predicted | Observed |
|---|---|---|---|---|---|---|---|---|
| Age under 26 | 146 | 0.317 | 0.750 | 49 | 0.428 | too small | 0.342 | 0.432 |

## Calibration warnings (`make pipeline`)

| Group | Size | Predicted | Observed | Standard errors | Warning |
|---|---|---|---|---|---|
| Age under 26 | 146 | 0.342 | 0.432 | 2.29 | yes |

## Next
"""


def test_results_that_match_the_run_pass():
    assert check_results.problems(RESULTS, CHOICE, [RUN]) == []


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("| 0.558 | 0.010 | 0.022 | yes", "| 0.559 | 0.010 | 0.022 | yes", "Model choice: .*'0.559' there"),
        ("| 0.670 |", "| 0.671 |", "Release: .*'0.671' there"),
        ("| 0.215 | 0.62 |", "| 0.215 | 0.99 |", "cost gate: .*'0.99' there"),
        ("| Held-out rows |", "| Other rows |", "'Held-out rows' is not in RESULTS.md"),
        ("| 0.767 |", "|  |", "Penalty choice: .*'' there"),
        ("too small | yes", "0.800 | yes", "Penalty choice: .*'0.800' there"),
        ("| 146 | 0.317", "| 147 | 0.317", "group: .*'147' there"),
        ("| 2.29 |", "| 2.28 |", "Calibration warnings: .*'2.28' there"),
        ("| 2.29 | yes |", "| 2.29 | |", "Calibration warnings: .*'yes' here"),
        ("promoted: first", "rejected: first", "Release: .*rejected"),
        ("too small | 0.342 | 0.432 |", "too small | 0.342 |", "7 cells, not 8"),
        (
            "| Age under 26 | 146 | 0.317",
            "| Age under 25 | 146 | 0.317",
            "'Age under 26' is not in RESULTS.md",
        ),
    ],
)
def test_a_changed_or_missing_number_is_a_problem(old, new, problem):
    assert RESULTS.count(old) == 1
    assert re.search(problem, "\n".join(check_results.problems(RESULTS.replace(old, new), CHOICE, [RUN])))


def test_a_missing_table_or_an_empty_run_is_a_failure():
    with pytest.raises(ValueError, match="no section 'Release'"):
        check_results.problems(RESULTS.replace("## Release", "## Launch"), CHOICE, [RUN])
    with pytest.raises(ValueError, match="no table"):
        check_results.problems(RESULTS.replace("| Model | ROC AUC", "Model, ROC AUC"), CHOICE, [RUN])
    assert "Release: the pipeline produced no rows" in check_results.problems(RESULTS, CHOICE, [])


def test_the_command_fails_on_a_difference(tmp_path, capsys):
    paths = [tmp_path / name for name in ("RESULTS.md", "selection.json", "runs.jsonl")]
    for path, text in zip(paths, (RESULTS, json.dumps(CHOICE), json.dumps(RUN)), strict=True):
        path.write_text(text)
    check_results.main(*paths)
    assert "ok    Release: 1 rows, 4 cells" in capsys.readouterr().out
    paths[0].write_text(RESULTS.replace("0.736", "0.746"))
    with pytest.raises(SystemExit, match="does not match"):
        check_results.main(*paths)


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
