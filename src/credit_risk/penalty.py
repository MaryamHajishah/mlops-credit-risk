"""Logistic regression with a penalty on the gap between applicants under 26 and the others.

The loss is scikit-learn's, C * (sum of the log losses) + |coefficients|^2 / 2 with a free intercept, plus
penalty * n * d^2 / 2. Here n is the number of training rows and d is the difference in mean log-odds of
default between the two age groups, among good applicants only (record 0021).

Age is used here, in training, and nowhere else. The result is an ordinary scikit-learn model of the other
answers, so it is saved, checked and served like any other.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

METHOD, MAX_ITER = "L-BFGS-B", 5000


def coefficients(X: np.ndarray, y, young, penalty: float, C: float = 1.0) -> tuple[np.ndarray, float]:
    """(coefficients, intercept) that minimise the loss above. `young` marks the applicants under 26."""
    y, young, n = np.asarray(y, float), np.asarray(young, bool), len(X)
    good = y == 0
    if not (good & young).any() or not (good & ~young).any():
        raise ValueError("the penalty needs good applicants in both age groups")
    # The intercept cancels, so d is this vector times the coefficients.
    gap = X[good & young].mean(axis=0) - X[good & ~young].mean(axis=0)

    def loss(parameters):
        w, log_odds = parameters[:-1], X @ parameters[:-1] + parameters[-1]
        d, error = gap @ w, expit(log_odds) - y
        value = C * np.sum(np.logaddexp(0, log_odds) - y * log_odds) + w @ w / 2 + penalty * n * d**2 / 2
        gradient = np.append(C * (X.T @ error) + w + penalty * n * d * gap, C * error.sum())
        return value / n, gradient / n  # per row, so the tolerances do not depend on the number of rows

    start = np.zeros(X.shape[1] + 1)
    found = minimize(
        loss, start, jac=True, method=METHOD, options={"maxiter": MAX_ITER, "ftol": 1e-14, "gtol": 1e-8}
    )
    if not found.success:
        raise RuntimeError(f"the penalised fit did not converge: {found.message}")
    return found.x[:-1], float(found.x[-1])


def fit_penalised(pipeline: Pipeline, X: pd.DataFrame, y, young, penalty: float) -> Pipeline:
    """Fit the pipeline of a logistic regression with the penalty. X does not contain age."""
    matrix = pipeline["preprocess"].fit_transform(X)
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    model: LogisticRegression = pipeline["model"]
    w, intercept = coefficients(matrix, y, young, penalty, model.C)
    model.classes_, model.n_features_in_ = np.array([0, 1]), matrix.shape[1]
    model.coef_, model.intercept_ = w.reshape(1, -1), np.array([intercept])
    return pipeline
