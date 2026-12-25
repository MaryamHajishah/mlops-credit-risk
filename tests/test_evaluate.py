import numpy as np
import pandas as pd
import pytest

from credit_risk.config import Costs, Gates
from credit_risk.evaluate import (
    attribute_ratio,
    calibration_warnings,
    cost_per_row,
    failed_gates,
    fairness_audit,
    fairness_warnings,
    metrics,
    paired_bootstrap,
    saving_over_no_model,
    share,
    trivial_cost,
)
from credit_risk.schema import CATEGORICAL
from credit_risk.scores import InvalidScore, positive_scores

COSTS = Costs(false_approve=5, false_review=1)
GATES = Gates(min_roc_auc=0.70, min_brier_skill=0.10)
GOOD = {"roc_auc": 0.8, "brier_skill": 0.25, "cost": 0.5, "trivial_cost": 0.7, "saving_confidence": 0.95}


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


BROKEN = {"nan": np.nan, "above its range": np.inf, "below its range": -np.inf, "missing": None}


@pytest.mark.parametrize("figure", GOOD)
@pytest.mark.parametrize("fault", BROKEN)
def test_a_broken_figure_never_passes_a_gate(figure, fault):
    m = GOOD | {figure: BROKEN[fault]}
    if fault == "missing":
        del m[figure]
    (failure,) = failed_gates(m, GATES)
    assert failure.startswith(figure) and "not a usable number" in failure


def test_the_comparison_of_two_models_needs_finite_costs():
    for broken in ([1.0, np.nan], [1.0, np.inf], [], [[1.0], [2.0]]):
        with pytest.raises(ValueError, match="finite numbers"):
            paired_bootstrap(broken, np.zeros_like(broken))


def test_a_share_is_1_only_if_every_resample_counted():
    assert [share(v) for v in (1, 0.9999, 0.995, 0.994, 0)] == ["1.00", ">0.99", ">0.99", "0.99", "0.00"]


class Fixed:
    """A model with the given scores for class 1."""

    def __init__(self, scores, columns=2, rest=None):
        self.scores, self.columns, self.rest = np.asarray(scores, float), columns, rest

    def predict_proba(self, X):
        rest = 1 - self.scores if self.rest is None else self.rest
        return np.column_stack([rest, self.scores])[:, -self.columns :]


@pytest.mark.parametrize(
    "model",
    [
        Fixed([0.2, np.nan]),
        Fixed([0.2, np.inf]),
        Fixed([0.2, 1.7], rest=[0.8, -0.7]),  # adds up to 1 and is no probability
        Fixed([0.2, -0.1], rest=[0.8, 1.1]),
        Fixed([0.2, 0.2], rest=[0.8, 0.2]),  # does not add up
        Fixed([0.2, 0.2], columns=1),
        Fixed([0.2]),  # one answer for two applicants
    ],
)
def test_only_a_probability_is_a_score(model):
    with pytest.raises(InvalidScore):
        positive_scores(model, pd.DataFrame({"x": [1, 2]}))
    assert positive_scores(Fixed([0, 1]), pd.DataFrame({"x": [1, 2]})).tolist() == [0, 1]


def made_up_saving(caught: int) -> tuple[float, float]:
    """(saving, confidence) of a made-up model on 200 applicants, 60 of them bad. It reviews the first
    `caught` of the bad ones and 35 good ones, and approves the others."""
    y = np.repeat([1, 0], [60, 140])
    review = np.r_[np.arange(60) < caught, np.arange(140) < 35]
    found = saving_over_no_model(y, cost_per_row(y, review.astype(float), 0.5, COSTS), COSTS)
    return found["saving"], found["confidence"]


def test_a_clear_saving_over_no_model_passes():
    saving, confidence = made_up_saving(caught=58)  # costs 0.225, and reviewing everyone 0.70
    assert saving == pytest.approx(0.475) and confidence > 0.99
    assert failed_gates(GOOD | {"saving_confidence": confidence}, GATES) == []


def test_a_model_that_costs_more_than_no_model_fails():
    saving, confidence = made_up_saving(caught=30)  # costs 0.925
    assert saving == pytest.approx(-0.225) and confidence < 0.10
    (failure,) = failed_gates(GOOD | {"saving_confidence": confidence}, GATES)
    assert f"only {confidence:.2f} of the resamples of the training rows save over the no-model" in failure


def test_a_model_that_is_only_luckily_cheaper_fails():
    saving, confidence = made_up_saving(caught=40)  # costs 0.675: lower, but that proves little
    assert saving == pytest.approx(0.025) and 0.5 < confidence < 0.9
    (failure,) = failed_gates(GOOD | {"cost": 0.675, "saving_confidence": confidence}, GATES)
    assert f"only {confidence:.2f} of the resamples" in failure and "0.90 are needed" in failure


def test_reviewing_everyone_saves_nothing():
    y = np.repeat([1, 0], [60, 140])
    found = saving_over_no_model(y, cost_per_row(y, np.ones(200), 0.5, COSTS), COSTS)
    assert found["saving"] == 0 and found["confidence"] == 0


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
    frame = applicants(25)  # 25 applicants aged 20, then 25 aged 40, for each of the four statuses
    young = (frame["age"] == 20).to_numpy()
    y = np.where(young & (np.arange(200) % 25 < 5), 1, 0)  # 20 of the 100 younger ones are bad
    proba = np.where(young & (np.arange(200) % 25 < 10), 0.9, 0.1)  # 40 of them go to review
    age = fairness_audit(frame, y, proba, threshold=0.5).set_index("group").loc[["under 26", "26 and over"]]
    assert age["n"].tolist() == [100, 100] and age["n_good"].tolist() == [80, 100]
    assert age["bad_rate"].tolist() == pytest.approx([0.2, 0])
    assert age["approval_rate"].tolist() == [0.6, 1] and age["ratio"].tolist() == [0.6, 1]
    assert age["approval_rate_if_good"].tolist() == [0.75, 1]
    assert age["ratio_if_good"].tolist() == [0.75, 1]
    assert age["n_bad"].tolist() == [20, 0]  # who is approved and does not repay is counted too
    assert age["approval_rate_if_bad"].iloc[0] == 0 and np.isnan(age["approval_rate_if_bad"].iloc[1])
    assert age["predicted_risk"].tolist() == pytest.approx([0.42, 0.1])  # 40 at 0.9 and 60 at 0.1


def test_rates_are_averaged_over_repeats():
    frame = applicants(25)
    first = np.where(frame["age"] == 20, 0.9, 0.1)  # nobody under 26 is approved, then everybody is
    audit = fairness_audit(frame, [0] * 200, np.column_stack([first, np.full(200, 0.1)]), 0.5)
    assert audit.set_index("group").loc["under 26", ["approval_rate", "ratio"]].tolist() == [0.5, 0.5]


def test_the_audit_has_no_sex_group():
    """One code covers people of both sexes, so only the four codes themselves are valid groups."""
    frame = applicants()
    audit = fairness_audit(frame, [0] * 8, [0.1] * 8, 0.5)
    assert set(audit["attribute"]) == {"age", "foreign_worker", "personal_status"}
    status = audit[audit.attribute == "personal_status"]
    assert set(status["group"]) == set(CATEGORICAL["personal_status_sex"])
    assert not set(audit["group"]) & {"female", "male"}


def test_a_small_group_is_shown_but_has_no_ratio():
    audit = fairness_audit(applicants(25), [0] * 200, [0.1] * 200, 0.5).set_index(["attribute", "group"])
    assert (audit.loc["personal_status", "n"] == 50).all()
    assert not audit["too_small"].any() and (audit["ratio"] == 1).all()  # 50 rows are enough
    audit = fairness_audit(applicants(25).iloc[1:], [0] * 199, [0.1] * 199, 0.5)
    small = audit[audit["too_small"]]
    assert small["n"].tolist() == [49] and small["attribute"].tolist() == ["personal_status"]
    assert small["approval_rate"].tolist() == [1] and small["ratio"].isna().all()


def test_a_small_group_is_never_the_reference():
    frame = applicants(25)
    frame["foreign_worker"] = ["yes"] * 49 + ["no"] * 151
    proba = np.where((frame["foreign_worker"] == "yes") | (np.arange(200) % 2 == 0), 0.1, 0.9)
    audit = fairness_audit(frame, [0] * 200, proba, 0.5)
    foreign = audit[audit["attribute"] == "foreign_worker"].set_index("group")
    assert foreign.loc["yes", "approval_rate"] == 1 and foreign.loc["no", "approval_rate"] < 0.51
    assert foreign.loc["no", "ratio"] == 1  # the higher rate comes from 49 people, so it is not used


def test_the_second_ratio_counts_good_applicants():
    y = np.where(np.arange(200) == 0, 1, 0)  # one bad applicant leaves 49 good ones with that status
    audit = fairness_audit(applicants(25), y, [0.1] * 200, 0.5)
    small = audit[audit["too_small_if_good"]]
    assert not audit["too_small"].any()
    assert small["n"].tolist() == [50] and small["n_good"].tolist() == [49]
    assert small["ratio"].tolist() == [1] and small["ratio_if_good"].isna().all()


def gaps(ratio, ratio_if_good, searched=True):
    row = {"attribute": "age", "group": "g", "ratio": ratio, "ratio_if_good": ratio_if_good}
    return fairness_warnings(pd.DataFrame([row]), 0.8, searched)


def test_a_ratio_below_the_target_is_a_warning():
    assert gaps(0.8, 0.8) == []  # the target itself is enough
    assert gaps(np.nan, np.nan) == []  # too small to judge
    assert len(gaps(0.79999, 0.9)) == 1 and "among applicants" in gaps(0.79999, 0.9)[0]
    assert len(gaps(0.9, 0.79)) == 1 and "among good applicants" in gaps(0.9, 0.79)[0]


def test_a_warning_says_when_no_fairer_version_was_searched():
    assert gaps(0.7, 0.9, searched=False)[-1] == "no fairer version of this model was searched"
    assert gaps(0.9, 0.9, searched=False) == []


def test_the_ratio_of_an_attribute_needs_every_group_to_be_judged():
    audit = pd.DataFrame({"attribute": ["age", "age", "x"], "ratio_if_good": [1.0, 0.7, np.nan]})
    assert attribute_ratio(audit, "age") == 0.7 and np.isnan(attribute_ratio(audit, "x"))


def calibrated_audit(n: int, bad: int, predicted: float = 0.2) -> pd.DataFrame:
    """An audit in which n applicants under 26 have `bad` bad outcomes. The 200 others fit exactly."""
    frame = pd.DataFrame({"age": [20] * n + [40] * 200, "foreign_worker": "no"})
    frame["personal_status_sex"] = "female: single"
    y = [1] * bad + [0] * (n - bad) + [1] * 40 + [0] * 160
    return fairness_audit(frame, y, [predicted] * n + [0.2] * 200, 0.5)


@pytest.mark.parametrize(("bad", "side"), [(30, "above"), (10, "below")])
def test_a_badly_calibrated_group_is_a_warning(bad, side):
    warnings = [w for w in calibration_warnings(calibrated_audit(100, bad)) if w.startswith("age")]
    # 0.1 away, and the standard error is sqrt(0.2 * 0.8 / 100) = 0.04
    rate = f"observed bad rate {bad / 100:.3f} is 2.50 standard errors {side}"
    assert warnings == [f"age under 26: {rate} the mean predicted risk 0.200"]


def test_a_calibration_warning_needs_a_judged_group_and_a_clear_difference():
    assert calibration_warnings(calibrated_audit(100, 20)) == []  # fits exactly
    assert calibration_warnings(calibrated_audit(100, 27)) == []  # 1.75 standard errors
    assert len(calibration_warnings(calibrated_audit(100, 28))) == 1  # 2.00
    assert len(calibration_warnings(calibrated_audit(50, 25))) >= 1  # 50 applicants are enough
    small = calibrated_audit(49, 49)  # everybody has a bad outcome, but there are only 49
    assert not [w for w in calibration_warnings(small) if w.startswith("age")]
    assert small.set_index("group").loc["under 26", ["standard_errors"]].isna().all()
