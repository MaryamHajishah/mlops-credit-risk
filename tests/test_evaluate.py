import numpy as np
import pandas as pd
import pytest

from credit_risk.config import Costs, Gates
from credit_risk.evaluate import (
    cost_per_row,
    failed_gates,
    fairness_audit,
    metrics,
    paired_bootstrap,
    trivial_cost,
)
from credit_risk.schema import CATEGORICAL

COSTS = Costs(false_approve=5, false_review=1)
GATES = Gates(min_roc_auc=0.70, min_brier_skill=0.10)
GOOD = {"roc_auc": 0.8, "brier_skill": 0.25, "cost": 0.5, "trivial_cost": 0.7}


def test_threshold_comes_from_the_costs():
    assert COSTS.threshold == pytest.approx(1 / 6)
    assert Costs(false_approve=1, false_review=1).threshold == 0.5


def test_cost_per_row():
    y = [1, 1, 0, 0]  # 1 is a bad applicant
    proba = [0.1, 0.9, 0.1, 0.9]
    assert cost_per_row(y, proba, 0.5, COSTS).tolist() == [5, 0, 0, 1]


def test_the_threshold_itself_means_review():
    assert cost_per_row([0, 1], [0.5, 0.5], 0.5, COSTS).tolist() == [1, 0]
    assert metrics([0, 1], [0.5, 0.5], 0.5, COSTS)["approval_rate"] == 0


def test_trivial_cost_is_the_cheaper_of_approving_or_reviewing_everyone():
    assert trivial_cost([1] * 3 + [0] * 7, COSTS) == pytest.approx(0.7)  # review everyone
    assert trivial_cost([1] * 1 + [0] * 99, COSTS) == pytest.approx(0.05)  # approve everyone


def test_metrics_reward_a_perfect_model():
    m = metrics([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0], 0.5, COSTS)
    assert m["roc_auc"] == 1 and m["brier"] == 0 and m["brier_skill"] == 1 and m["cost"] == 0
    assert m["approval_rate"] == 0.5


def test_constant_predictions_have_no_skill():
    m = metrics([0, 0, 0, 1], [0.25] * 4, 0.5, COSTS)
    assert m["roc_auc"] == 0.5 and m["brier_skill"] == pytest.approx(0)


def test_gates():
    assert failed_gates(GOOD, GATES) == []
    assert failed_gates(GOOD | {"roc_auc": 0.70, "brier_skill": 0.10}, GATES) == []  # the limit passes
    assert "roc_auc" in failed_gates(GOOD | {"roc_auc": 0.69}, GATES)[0]
    assert "brier_skill" in failed_gates(GOOD | {"brier_skill": 0.05}, GATES)[0]
    assert "no-model" in failed_gates(GOOD | {"cost": 0.7}, GATES)[0]


def test_bootstrap_confidence():
    rng = np.random.default_rng(0)
    cost = rng.choice([0.0, 1.0, 5.0], 200)
    assert paired_bootstrap(cost, cost)["confidence"] == 0  # a copy is not an improvement
    better = paired_bootstrap(cost + 0.2, cost)
    assert better["confidence"] == 1 and better["saving"] == pytest.approx(0.2)
    noise = paired_bootstrap(cost, rng.permutation(cost))
    assert 0.05 < noise["confidence"] < 0.95 and noise["low"] < 0 < noise["high"]


def applicants(n: int = 1) -> pd.DataFrame:
    """n made-up applicants for each personal status, half of them under 26."""
    statuses = CATEGORICAL["personal_status_sex"]
    rows = [(s, age, "no") for s in statuses for age in (20, 40) for _ in range(n)]
    return pd.DataFrame(rows, columns=["personal_status_sex", "age", "foreign_worker"])


def test_fairness_audit():
    frame = applicants()  # 8 rows, ages 20 and 40 in turn
    y = [1, 0, 0, 0, 0, 0, 0, 0]
    audit = fairness_audit(frame, y, proba=[0.9, 0.1] + [0.1] * 6, threshold=0.5)
    age = audit[audit.attribute == "age"].set_index("group")
    assert age["n"].to_dict() == {"26 and over": 4, "under 26": 4}
    assert age.loc["under 26", "approval_rate"] == 0.75 and age.loc["26 and over", "approval_rate"] == 1
    assert age.loc["under 26", "ratio"] == 0.75 and age.loc["26 and over", "ratio"] == 1
    assert age.loc["under 26", "bad_rate"] == 0.25 and age.loc["under 26", "approval_rate_if_good"] == 1


def test_the_audit_has_no_sex_group():
    """One code covers people of both sexes, so only the four codes themselves are valid groups."""
    frame = applicants()
    audit = fairness_audit(frame, [0] * 8, [0.1] * 8, 0.5)
    assert set(audit["attribute"]) == {"age", "foreign_worker", "personal_status"}
    status = audit[audit.attribute == "personal_status"]
    assert set(status["group"]) == set(CATEGORICAL["personal_status_sex"])
    assert not set(audit["group"]) & {"female", "male"}


def test_a_small_group_is_marked():
    audit = fairness_audit(applicants(25), [0] * 200, [0.1] * 200, 0.5).set_index(["attribute", "group"])
    assert (audit.loc["personal_status", "n"] == 50).all()
    assert not audit["too_small"].any()  # 50 rows are enough
    audit = fairness_audit(applicants(25).iloc[1:], [0] * 199, [0.1] * 199, 0.5)
    small = audit[audit["too_small"]]
    assert small["n"].tolist() == [49] and small["attribute"].tolist() == ["personal_status"]
