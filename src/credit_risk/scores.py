"""The only way a probability leaves a model. Training, promotion, the reports and the API all use it."""

import numpy as np


class InvalidScore(ValueError):
    """The model did not give one probability per applicant, so there is nothing to decide with."""


def positive_scores(pipeline, X) -> np.ndarray:
    """The probability of `bad` for every row. Every comparison with nan is false and a score below 0 is
    below any threshold, so without these checks a broken model approves everybody."""
    try:
        raw = np.asarray(pipeline.predict_proba(X), dtype=float)
    except (TypeError, ValueError) as exc:
        raise InvalidScore(f"the model gave no scores: {exc}") from exc
    if raw.shape != (len(X), 2):
        raise InvalidScore(f"the scores have the shape {raw.shape} and not {(len(X), 2)}")
    if not np.isfinite(raw).all():
        raise InvalidScore("a score is not a finite number")
    if (raw < 0).any() or (raw > 1).any() or not np.allclose(raw.sum(axis=1), 1, atol=1e-6):
        raise InvalidScore("a score is not a probability")
    return raw[:, 1]
