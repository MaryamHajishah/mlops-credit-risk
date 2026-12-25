"""The report tables, on made-up data. Nothing is written into docs/."""

import numpy as np
import pandas as pd
import pytest

import credit_risk.audit as audit
import credit_risk.select as select
from conftest import ROOT
from credit_risk.config import load_config


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(audit, "SPLITS", 2)
    monkeypatch.setattr(audit, "RESAMPLES", 50)


def test_the_audit_runs_from_start_to_end(workspace, edit, small, tmp_path, monkeypatch, capsys):
    edit("selection.candidates", ["logistic_regression"])
    edit("selection.folds", 2)
    select.run(workspace, tmp_path / "selection.json")
    charts = {p: p.read_bytes() for p in (ROOT / "docs" / "img").iterdir()}
    arguments = [
        "--params",
        workspace,
        "--selection",
        tmp_path / "selection.json",
        "--images",
        tmp_path / "img",
    ]
    monkeypatch.setattr("sys.argv", ["audit", *map(str, arguments)])
    audit.main()
    shown = capsys.readouterr().out
    for heading in (
        "Decision policies on the 120 held-out rows",
        "Cost per applicant if a review costs r",
        "The released model is cheaper than reviewing everyone if",
        "Cost per applicant for other shares of bad applicants",
        "Approval ratio by age among good applicants",
        "Stability over 2 random splits",
        "Decisions by group, as released",
        "without telephone",
        "three answers, penalty",
    ):
        assert heading in shown
    assert shown.count("\nwithout ") == 17
    assert sorted(p.name for p in (tmp_path / "img").iterdir()) == ["cost-dark.svg", "cost-light.svg"]
    assert not (tmp_path / "docs").exists()
    assert charts == {p: p.read_bytes() for p in (ROOT / "docs" / "img").iterdir()}


Y = np.repeat([1, 0], [30, 70])
# 5 of 30 bad applicants and 40 of 70 good ones are approved
APPROVED = np.r_[np.arange(30) < 5, np.arange(70) < 40].astype(float)


def test_the_cost_of_a_review_changes_the_best_policy(workspace):
    cfg = load_config(workspace)
    proba = (1 - APPROVED).reshape(-1, 1)
    table, limit = audit.review_costs(cfg, Y, proba)
    assert table.loc[(1, 0), "released model"] == pytest.approx(0.25 + 0.30)  # the cost matrix
    assert table.loc[(1, 0), ["review everyone", "approve everyone"]].tolist() == pytest.approx([0.7, 1.5])
    assert table.loc[(0, 0), "cheapest"] == "review everyone"  # a review that costs nothing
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
    assert sample["released model"] == pytest.approx(0.55)  # the share in the rows, so nothing is reweighted
    assert sample["released model"] == pytest.approx(sample["with corrected probabilities"])
    assert rare["approve everyone"] == pytest.approx(0.1)
    assert rare["approve everyone"] < rare["released model"]


def test_the_interval_of_the_ratio_by_age():
    ages = pd.DataFrame({"age": np.tile([20, 40], 200)})
    y = np.zeros(400)
    proba = np.where((ages["age"] == 20) & (np.arange(400) % 4 == 0), 0.9, 0.1).reshape(-1, 1)
    found = audit.ratio_interval(ages, y, proba, 0.5, 0.8)
    assert found["ratio"] == 0.5 and 0.4 < found["low"] < 0.5 < found["high"] < 0.6
    assert found["target or more"] == 0
    same = audit.ratio_interval(ages, y, np.full((400, 1), 0.1), 0.5, 0.8)
    assert same == {"ratio": 1, "low": 1, "high": 1, "target or more": 1}
