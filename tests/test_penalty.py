import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from credit_risk.penalty import coefficients


@pytest.fixture(scope="module")
def data():
    """Applicants under 26 have a higher first answer, whatever their outcome, and it raises the risk."""
    rng = np.random.default_rng(0)
    young = rng.random(800) < 0.25
    X = rng.normal(size=(800, 4)) + np.outer(young, [1.0, 0, 0, 0])
    y = (X @ [1.0, 0.8, 0, 0] + rng.logistic(size=800) > 1.2).astype(int)
    return X, y, young


def gap(X, y, young, w) -> float:
    log_odds, good = X @ w, y == 0
    return abs(log_odds[good & young].mean() - log_odds[good & ~young].mean())


@pytest.mark.parametrize("C", [1.0, 0.05])
def test_a_penalty_of_0_gives_the_coefficients_of_scikit_learn(data, C):
    X, y, young = data
    w, intercept = coefficients(X, y, young, 0, C)
    reference = LogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(X, y)
    assert w == pytest.approx(reference.coef_[0], abs=1e-5)
    assert intercept == pytest.approx(reference.intercept_[0], abs=1e-5)


def test_a_larger_penalty_gives_a_smaller_gap(data):
    X, y, young = data
    gaps = [gap(X, y, young, coefficients(X, y, young, p)[0]) for p in (0, 0.03, 0.1, 0.3, 1)]
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[0] > 0.5 and gaps[-1] < 0.5 * gaps[0]


def test_the_penalised_loss_is_the_one_in_the_record(data):
    """No small step from the solution makes the written loss smaller, so the gradient is right as well."""
    X, y, young = data
    good, penalty, C = y == 0, 0.3, 0.7

    def loss(w, b):
        z = X @ w + b
        d = z[good & young].mean() - z[good & ~young].mean()
        return C * np.sum(np.log1p(np.exp(z)) - y * z) + w @ w / 2 + penalty * len(X) * d**2 / 2

    w, b = coefficients(X, y, young, penalty, C)
    best = loss(w, b)
    for step in (*np.eye(5) * 0.01, *np.eye(5) * -0.01):
        assert loss(w + step[:4], b + step[4]) > best


def test_both_age_groups_need_good_applicants(data):
    X, y, _ = data
    with pytest.raises(ValueError, match="both age groups"):
        coefficients(X, y, pd.Series(False, index=range(len(X))), 0.1)
