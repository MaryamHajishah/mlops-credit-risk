"""Reasons for one decision: which answers raised this applicant's risk above that of the average applicant.

Each answer is replaced, one at a time, by every value of its distribution in the training data. The effect is
the applicant's log-odds of default minus the average of the log-odds with the replaced values, weighted by
their training shares (record 0020). This works for any model and costs one call to the model per request.

On the log-odds scale, and only for a model that adds up its answers there and with answers taken as
independent, that average is the coefficient times the distance from the mean, which is also the SHAP value.
The `effect` in the response is not on that scale. It is a difference in probability, which is not linear, so
the effects do not add up to the score. They name risk-raising factors in this model. They are not causes.

The EU Consumer Credit Directive (2023/2225, Art. 18(8)) gives an applicant the right to a clear
explanation when an automated assessment is involved. These reasons are the input for that explanation;
the reviewer who handles a `review` decision gives the explanation itself.
"""

import numpy as np
import pandas as pd

from .scores import positive_scores

POINTS = 20  # quantile midpoints that stand for the distribution of a number
EPSILON = 1e-6  # keeps the log-odds of a probability of 0 or 1 finite


def typical_applicant(X: pd.DataFrame) -> dict[str, float | str]:
    """Median of each numeric answer and most frequent value of each category: the MLflow input example."""
    return {
        c: float(X[c].median()) if pd.api.types.is_numeric_dtype(X[c]) else str(X[c].mode().iloc[0])
        for c in X
    }


def answer_distributions(X: pd.DataFrame) -> dict[str, dict[str, list]]:
    """Values and weights of each answer in the training data. Stored inside the model, without any row."""
    distributions = {}
    for c in X:
        if pd.api.types.is_numeric_dtype(X[c]):
            midpoints = (np.arange(POINTS) + 0.5) / POINTS
            values, weights = np.quantile(X[c], midpoints).tolist(), [1 / POINTS] * POINTS
        else:
            shares = X[c].value_counts(normalize=True).sort_index()
            values, weights = shares.index.tolist(), shares.tolist()
        distributions[c] = {"values": values, "weights": weights}
    return distributions


def _log_odds(probability):
    p = np.clip(probability, EPSILON, 1 - EPSILON)
    return np.log(p / (1 - p))


def log_odds_effects(
    pipeline, applicant: pd.DataFrame, distributions: dict
) -> tuple[float, dict[str, float]]:
    """The applicant's log-odds of default, and how far each answer moves them from the average."""
    answers = [c for c in applicant if c in distributions]
    ends = np.cumsum([1] + [len(distributions[c]["values"]) for c in answers])
    variants = {}
    for c in applicant:  # float even for a whole number, which would otherwise truncate the midpoints
        number = pd.api.types.is_numeric_dtype(applicant[c])
        variants[c] = np.full(ends[-1], applicant[c].iloc[0], dtype=float if number else object)
    for c, start, end in zip(answers, ends, ends[1:], strict=False):
        variants[c][start:end] = distributions[c]["values"]
    log_odds = _log_odds(positive_scores(pipeline, pd.DataFrame(variants)))
    return float(log_odds[0]), {
        c: float(log_odds[0] - np.average(log_odds[start:end], weights=distributions[c]["weights"]))
        for c, start, end in zip(answers, ends, ends[1:], strict=False)
    }


def _plain(value):
    """numpy scalars are not JSON serialisable."""
    return value.item() if hasattr(value, "item") else value


def reasons(pipeline, applicant: pd.DataFrame, distributions: dict, top: int = 3) -> list[dict]:
    """The answers that raise the default probability the most, largest effect first.

    `effect` is the default probability minus the probability without the answer's log-odds effect. Both
    scales give the same order, because every effect is taken from the same log-odds. An answer that is
    average or better is never a reason, so a low-risk applicant can get an empty list.
    """
    total, effects = log_odds_effects(pipeline, applicant, distributions)
    found = []
    for column, effect in sorted(effects.items(), key=lambda pair: -pair[1])[:top]:
        difference = round(float(1 / (1 + np.exp(-total)) - 1 / (1 + np.exp(effect - total))), 4)
        if difference > 0:  # after rounding, so no reason is ever shown with an effect of 0
            found.append(
                {"feature": column, "value": _plain(applicant[column].iloc[0]), "effect": difference}
            )
    return found
