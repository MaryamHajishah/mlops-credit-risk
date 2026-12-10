import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from conftest import synthetic_frame
from credit_risk.explain import reasons, typical_applicant
from credit_risk.schema import FEATURES, NUMERIC


@pytest.fixture
def model_and_typical():
    """Risk rises with duration and falls with credit_amount in this made-up data."""
    df = pd.DataFrame({"duration": range(1, 101), "credit_amount": [1000.0] * 50 + [5000.0] * 50})
    y = (df["duration"] > 60).astype(int)
    df["duration"] = df["duration"].astype(float)
    return LogisticRegression(max_iter=1000).fit(df, y), typical_applicant(df)


def test_typical_applicant_uses_medians_and_most_frequent_values():
    frame = synthetic_frame()[FEATURES]
    typical = typical_applicant(frame)
    assert set(typical) == set(FEATURES)
    assert typical["duration"] == frame["duration"].median()
    assert typical["purpose"] == frame["purpose"].mode().iloc[0]
    assert all(isinstance(typical[c], float) for c in NUMERIC if c in FEATURES)


def test_the_answer_that_raises_the_risk_comes_first(model_and_typical):
    model, typical = model_and_typical
    applicant = pd.DataFrame([{"duration": 95.0, "credit_amount": typical["credit_amount"]}])
    found = reasons(model, applicant, typical)
    assert [r["feature"] for r in found] == ["duration"]
    assert found[0]["value"] == 95.0 and found[0]["typical"] == typical["duration"]
    assert found[0]["effect"] > 0.5


def test_a_typical_applicant_has_no_reasons(model_and_typical):
    model, typical = model_and_typical
    assert reasons(model, pd.DataFrame([typical]), typical) == []


def test_answers_that_lower_the_risk_are_not_reasons(model_and_typical):
    model, typical = model_and_typical
    applicant = pd.DataFrame([{"duration": 2.0, "credit_amount": typical["credit_amount"]}])
    assert reasons(model, applicant, typical) == []


def test_at_most_top_reasons_largest_first():
    frame = synthetic_frame()
    X, y = frame[["duration", "credit_amount", "residence_since"]], (frame["class"] == "bad").astype(int)
    model, typical = LogisticRegression(max_iter=1000).fit(X, y), typical_applicant(X)
    risky = pd.DataFrame([{"duration": 72.0, "credit_amount": 18000.0, "residence_since": 4.0}])
    found = reasons(model, risky, typical, top=2)
    assert 1 <= len(found) <= 2
    effects = [r["effect"] for r in found]
    assert effects == sorted(effects, reverse=True) and all(e > 0 for e in effects)
