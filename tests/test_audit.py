"""The report tables, on made-up data. Nothing is written into docs/."""

import mlflow
import numpy as np
import pandas as pd
import pytest

import credit_risk.audit as audit
import credit_risk.select as select
from conftest import ROOT
from conftest import release as run
from credit_risk.config import load_config
from credit_risk.export import export


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(audit, "SPLITS", 2)
    monkeypatch.setattr(audit, "RESAMPLES", 50)


@pytest.fixture
def report(workspace, edit, small, tmp_path, monkeypatch, capsys):
    """report() releases a model of the first given type and returns what the audit prints about it."""

    def _report(*candidates, extra=()) -> str:
        edit("selection.candidates", list(candidates))
        edit("selection.folds", 2)
        selection, model = tmp_path / "selection.json", tmp_path / "model"
        select.run(workspace, selection)
        run(workspace, selection=selection)
        export(dst=model, params=workspace)
        arguments = ["--params", workspace, "--selection", selection, "--model", model, *extra]
        monkeypatch.setattr("sys.argv", ["audit", *map(str, arguments)])
        capsys.readouterr()
        audit.main()
        return capsys.readouterr().out

    return _report


def test_the_audit_runs_from_start_to_end(report, tmp_path):
    charts = {p: p.read_bytes() for p in (ROOT / "docs" / "img").iterdir()}
    shown = report("logistic_regression", extra=("--images", tmp_path / "img"))
    for heading in (
        "RELEASED MODEL: credit-risk-sgc v1",
        "Its decisions on the 120 held-out rows",
        "released model at 1/6",
        ": the same recipe as the released model",
        "Cost per applicant if a review costs r",
        "At the frozen cutoff of 1/6 the model is cheaper than reviewing everyone if",
        "Cost per applicant for other shares of bad applicants",
        "Approval rate of good applicants under 26 divided by that of the others",
        "Stability over 2 random splits",
        "Decisions by group, this recipe on all 600 applicants",
        "The same number of reviews for every version",
        "3 answers, no penalty",
        "without telephone",
        "three answers, penalty",
    ):
        assert heading in shown
    assert shown.count("\nwithout ") == 17
    assert sorted(p.name for p in (tmp_path / "img").iterdir()) == ["cost-dark.svg", "cost-light.svg"]
    assert not (tmp_path / "docs").exists()
    assert charts == {p: p.read_bytes() for p in (ROOT / "docs" / "img").iterdir()}


def test_the_audit_of_boosting_says_what_does_not_apply(report):
    shown = report("gradient_boosting")
    assert "DEVELOPMENT, gradient_boosting" in shown and "the same recipe as the released model" in shown
    assert "not applicable to gradient_boosting" in shown and "Stability over" not in shown


def test_the_audit_stops_if_the_export_is_not_the_champion(report, workspace, edit):
    report("logistic_regression")
    mlflow.MlflowClient().set_registered_model_alias("credit-risk-sgc", "champion", run(workspace)["version"])
    with pytest.raises(SystemExit, match="run `make export` first"):
        audit.main()


@pytest.mark.parametrize(
    ("threshold", "label"),
    [(1 / 6, "1/6"), (0.25, "0.25"), (0.9, "0.9"), (2 / 3, "2/3"), (0.1234567, "0.1235")],
)
def test_a_threshold_has_its_own_label(threshold, label):
    assert audit.cutoff(threshold) == label


def test_the_outer_folds_judge_rows_that_the_selection_never_saw(workspace, edit, small, monkeypatch):
    edit("selection.candidates", ["logistic_regression"])
    edit("selection.folds", 2)
    monkeypatch.setattr(audit, "OUTER", (1,))
    choose, score, chosen_on, judged = audit.select, audit.positive_scores, [], []

    def spy_select(cfg, X, y):
        chosen_on.append(set(X.index))
        return choose(cfg, X, y)

    def spy_score(model, X):
        judged.append(set(X.index))
        return score(model, X)

    monkeypatch.setattr(audit, "select", spy_select)
    monkeypatch.setattr(audit, "positive_scores", spy_score)
    cfg = load_config(workspace)
    (X, _, y, _), *_ = audit.load_split(cfg)
    figures, choices = audit.nested(cfg, X, y)
    assert len(chosen_on) == len(judged) == 5 == choices.iloc[:, 0].sum()
    assert not any(seen & rest for seen, rest in zip(chosen_on, judged, strict=True))
    assert set.union(*judged) == set(X.index)
    assert figures["best policy without a model"] == "0.700"


Y = np.repeat([1, 0], [30, 70])
# 5 of 30 bad applicants and 40 of 70 good ones are approved
APPROVED = np.r_[np.arange(30) < 5, np.arange(70) < 40].astype(float)


def test_the_cost_of_a_review_changes_the_best_policy(workspace):
    cfg = load_config(workspace)
    proba = (1 - APPROVED).reshape(-1, 1)
    table, limit = audit.review_costs(cfg, Y, proba)
    assert table.loc[(1, 0), "model at 1/6"] == pytest.approx(0.25 + 0.30)  # the cost matrix
    assert table.loc[(1, 0), ["review everyone", "approve everyone"]].tolist() == pytest.approx([0.7, 1.5])
    assert table.loc[(0, 0), "model at 1/6"] > table.loc[(0, 0), "review everyone"] == 0  # a free review
    # At the cutoff of the cost matrix the two columns are one rule. With other costs the cutoff moves.
    assert table.loc[(1, 0), "model at the matching cutoff"] == table.loc[(1, 0), "model at 1/6"]
    middling = np.full((100, 1), 0.15)
    table, _ = audit.review_costs(cfg, Y, middling)
    assert table.loc[(0, 0.5), "model at 1/6"] == pytest.approx(1.5)  # everyone is approved
    assert table.loc[(0, 0.5), "model at the matching cutoff"] == 0.5  # the cutoff is 0.10: all to review
    assert "0.40 * g + 0.45 * r > 0.25" in limit and "r > 0.56, or 11%" in limit
    at_the_limit = [audit.policy_cost(Y, a, 5, 0.25 / 0.45, 0) for a in (APPROVED, 0 * APPROVED)]
    assert at_the_limit[0] == pytest.approx(at_the_limit[1])


def test_the_correction_of_the_probabilities():
    assert audit.corrected(np.array([0.3]), 0.3, 0.05) == pytest.approx(0.05)  # the average applicant
    assert audit.corrected(np.array([0.0, 0.2, 1.0]), 0.3, 0.3) == pytest.approx([0, 0.2, 1])
    # A rule on the corrected probability is the same rule with another cut on the original one.
    odds = (1 / 6) / (5 / 6) * (0.3 / 0.7) / (0.05 / 0.95)
    assert audit.corrected(np.array([odds / (1 + odds)]), 0.3, 0.05) == pytest.approx(1 / 6)


def test_fewer_bad_applicants_favour_approving_everyone(workspace):
    cfg = load_config(workspace)
    table = audit.base_rates(cfg, Y, (1 - APPROVED).reshape(-1, 1))
    sample, rare = table.loc["30% bad"], table.loc["2% bad"]
    assert sample["model at 1/6"] == pytest.approx(0.55)  # the share in the rows, so nothing is reweighted
    assert sample["model at 1/6"] == pytest.approx(sample["with corrected probabilities"])
    assert rare["approve everyone"] == pytest.approx(0.1)
    assert rare["approve everyone"] < rare["model at 1/6"]


def test_the_interval_of_the_ratio_by_age():
    ages = pd.DataFrame({"age": np.tile([20, 40], 200)})
    y = np.zeros(400)
    proba = np.where((ages["age"] == 20) & (np.arange(400) % 4 == 0), 0.9, 0.1).reshape(-1, 1)
    found = audit.ratio_interval(ages, y, proba, 0.5, 0.8)
    assert found["ratio"] == 0.5 and 0.4 < found["low"] < 0.5 < found["high"] < 0.6
    assert found["target or more"] == 0
    same = audit.ratio_interval(ages, y, np.full((400, 1), 0.1), 0.5, 0.8)
    assert same == {"ratio": 1, "low": 1, "high": 1, "target or more": 1}
