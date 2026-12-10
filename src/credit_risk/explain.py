"""Reasons for one decision: which answers raised this applicant's risk above a typical applicant's.

Each answer is replaced, one at a time, by the typical value from the training data, and the applicant is
scored again. The drop in default probability is that answer's effect. This works for any model and costs
one call to the model per request. It looks at one answer at a time, so it does not show interactions
between answers, and the effects do not have to add up to the score.

The EU Consumer Credit Directive (2023/2225, Art. 18(8)) gives an applicant the right to a clear
explanation when an automated assessment is involved. These reasons are the input for that explanation;
the reviewer who handles a `review` decision gives the explanation itself.
"""

import pandas as pd


def typical_applicant(X: pd.DataFrame) -> dict[str, float | str]:
    """Median of each numeric answer and most frequent value of each category. Stored inside the model."""
    return {
        c: float(X[c].median()) if pd.api.types.is_numeric_dtype(X[c]) else str(X[c].mode().iloc[0])
        for c in X
    }


def _plain(value):
    """numpy scalars are not JSON serialisable."""
    return value.item() if hasattr(value, "item") else value


def reasons(pipeline, applicant: pd.DataFrame, typical: dict, top: int = 3) -> list[dict]:
    """The answers that raise the default probability the most, largest effect first.

    Only answers that differ from the typical value and raise the risk are returned, so a typical or
    low-risk applicant can get an empty list.
    """
    row = applicant.iloc[[0]].reset_index(drop=True)
    changed = [c for c in row if c in typical and row.at[0, c] != typical[c]]
    if not changed:
        return []
    variants = pd.concat([row] * (len(changed) + 1), ignore_index=True)
    for i, column in enumerate(changed, start=1):
        variants.at[i, column] = typical[column]
    proba = pipeline.predict_proba(variants)[:, 1]
    effects = sorted(zip(changed, proba[0] - proba[1:], strict=True), key=lambda pair: -pair[1])
    return [
        {
            "feature": column,
            "value": _plain(row.at[0, column]),
            "typical": typical[column],
            "effect": round(float(effect), 4),
        }
        for column, effect in effects[:top]
        if effect > 0
    ]
