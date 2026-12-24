import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_frame
from credit_risk.config import Model
from credit_risk.explain import answer_distributions, log_odds_effects, reasons, typical_applicant
from credit_risk.schema import CATEGORICAL, FEATURES, NUMERIC
from credit_risk.serve import EXAMPLE
from credit_risk.train import build_model, fitter


@pytest.fixture(scope="module")
def training():
    frame = synthetic_frame()
    return frame[FEATURES], (frame["class"] == "bad").astype(int)


@pytest.fixture(scope="module", params=["logistic_regression", "gradient_boosting"])
def fitted(request, training):
    return build_model(Model(type=request.param), FEATURES).fit(*training), answer_distributions(training[0])


@pytest.fixture(scope="module", params=[None, 0.3], ids=["plain", "penalty"])
def logistic(request):
    frame = synthetic_frame()
    X, y = frame[FEATURES], (frame["class"] == "bad").astype(int)
    model = fitter(Model(type="logistic_regression"), frame, FEATURES, request.param)(X, y)
    return model, answer_distributions(X)


def effects_from_the_coefficients(model, applicant: dict, distributions: dict) -> dict[str, float]:
    """Exact SHAP value of each answer for independent features: its term minus the average term."""
    scaler = model["preprocess"].named_transformers_["num"]
    encoder = model["preprocess"].named_transformers_["cat"]
    numbers = [c for c in NUMERIC if c in FEATURES]
    categories = [c for c in CATEGORICAL if c in FEATURES]
    coefficients = list(model["model"].coef_[0])
    terms = {}
    for c, scale in zip(numbers, scaler.scale_, strict=True):
        slope = coefficients.pop(0) / scale
        terms[c] = {v: slope * v for v in [*distributions[c]["values"], applicant[c]]}
    for c, levels in zip(categories, encoder.categories_, strict=True):
        terms[c] = {level: coefficients.pop(0) for level in levels}
    assert not coefficients
    return {
        c: terms[c][applicant[c]]
        - sum(w * terms[c][v] for v, w in zip(d["values"], d["weights"], strict=True))
        for c, d in distributions.items()
    }


@pytest.mark.parametrize(
    "applicant", [EXAMPLE, EXAMPLE | {"duration": 72, "status": "no checking account", "purpose": "business"}]
)
def test_the_effect_of_every_answer_equals_the_value_from_the_coefficients(logistic, applicant):
    model, distributions = logistic
    total, effects = log_odds_effects(model, pd.DataFrame([applicant]), distributions)
    expected = effects_from_the_coefficients(model, applicant, distributions)
    assert set(effects) == set(expected) == set(FEATURES)
    assert effects == pytest.approx(expected, abs=1e-9)
    assert total == pytest.approx(model.decision_function(pd.DataFrame([applicant]))[0], abs=1e-9)


def test_the_stored_distributions(training):
    X, _ = training
    stored = answer_distributions(X)
    assert set(stored) == set(FEATURES)
    for column, d in stored.items():
        assert sum(d["weights"]) == pytest.approx(1) and len(d["values"]) == len(d["weights"])
        if column in NUMERIC:
            assert len(d["values"]) == 20 and d["values"] == sorted(d["values"])
            assert np.mean(d["values"]) == pytest.approx(X[column].mean(), rel=0.02)
        else:
            shares = dict(zip(d["values"], d["weights"], strict=True))
            assert shares == pytest.approx(X[column].value_counts(normalize=True).to_dict())


def test_an_account_status_that_is_average_or_better_is_not_a_reason(logistic):
    model, distributions = logistic
    given = {}
    for status in CATEGORICAL["status"]:
        applicant = EXAMPLE | {"status": status}
        better = effects_from_the_coefficients(model, applicant, distributions)["status"] <= 0
        found = [r["feature"] for r in reasons(model, pd.DataFrame([applicant]), distributions, top=99)]
        assert ("status" in found) != better
        given[status] = "status" in found
    assert given["< 0 DM"] and not all(given.values())


def test_reasons_are_positive_and_largest_first(fitted):
    model, distributions = fitted
    for seed in range(20):
        applicant = synthetic_frame(1, seed)[FEATURES]
        everything = reasons(model, applicant, distributions, top=99)
        effects = [r["effect"] for r in everything]
        assert effects == sorted(effects, reverse=True) and all(e > 0 for e in effects)
        assert reasons(model, applicant, distributions) == everything[:3]
        assert all(set(r) == {"feature", "value", "effect"} for r in everything)


def test_the_answer_that_raises_the_risk_comes_first(fitted):
    model, distributions = fitted
    risky = pd.DataFrame([EXAMPLE | {"duration": 72.0}])
    found = reasons(model, risky, distributions)
    assert {r["feature"] for r in found[:2]} == {"duration", "status"}
    safe = pd.DataFrame([EXAMPLE | {"duration": 4.0, "status": "no checking account"}])
    assert not {r["feature"] for r in reasons(model, safe, distributions)} & {"duration", "status"}


def test_one_call_to_the_model(logistic, monkeypatch):
    model, distributions = logistic
    calls, predict = [], type(model).predict_proba

    def spy(self, X):
        calls.append(len(X))
        return predict(self, X)

    monkeypatch.setattr(type(model), "predict_proba", spy)
    reasons(model, pd.DataFrame([EXAMPLE]), distributions)
    assert calls == [1 + sum(len(d["values"]) for d in distributions.values())]


def test_probabilities_of_0_and_1_are_safe():
    class Certain:
        def predict_proba(self, X):
            bad = (X["status"] == "bad").to_numpy(float)
            return np.column_stack([1 - bad, bad])

    distributions = {"status": {"values": ["bad", "good"], "weights": [0.5, 0.5]}}
    found = reasons(Certain(), pd.DataFrame([{"status": "bad"}]), distributions)
    assert [r["feature"] for r in found] == ["status"] and 0 < found[0]["effect"] <= 1
    assert reasons(Certain(), pd.DataFrame([{"status": "good"}]), distributions) == []


def test_typical_applicant_uses_medians_and_most_frequent_values(training):
    X, _ = training
    typical = typical_applicant(X)
    assert set(typical) == set(FEATURES)
    assert typical["duration"] == X["duration"].median()
    assert typical["purpose"] == X["purpose"].mode().iloc[0]
    assert all(isinstance(typical[c], float) for c in NUMERIC if c in FEATURES)
