"""Drift detection with the Population Stability Index (PSI), the usual measure in credit scoring.

PSI compares how values are spread over bins now with how they were spread in training.
Usual reading: below 0.10 stable, 0.10 to 0.25 watch, above 0.25 act.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WATCH, ACT = 0.10, 0.25
MIN_ROWS = 200  # with fewer rows PSI is mostly sampling noise


def _label(value) -> str:
    return f"{value:g}" if isinstance(value, int | float) else str(value)


def _shares(values: pd.Series) -> dict[str, float]:
    return values.map(_label).value_counts(normalize=True).to_dict()


def _numeric_reference(values: pd.Series, bins: int = 10) -> dict:
    inner = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
    return {"edges": inner.tolist(), "share": _numeric_share(values, inner)}


def _numeric_share(values, inner_edges) -> list[float]:
    counts = np.bincount(np.searchsorted(inner_edges, values, side="right"), minlength=len(inner_edges) + 1)
    return (counts / counts.sum()).tolist()


def build_reference(X: pd.DataFrame, scores) -> dict:
    """Bin shares of every feature and of the score in the training data. Stored inside the model."""
    reference = {"score": _numeric_reference(pd.Series(scores))}
    for col in X:
        # Quantile bins would merge the values of a short scale such as 1 to 4 and hide a shift.
        if pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique() > 10:
            reference[col] = _numeric_reference(X[col])
        else:
            reference[col] = {"levels": _shares(X[col])}
    return reference


def psi(expected, actual, floor: float = 1e-3) -> float:
    """Sum of (actual - expected) * ln(actual / expected). The floor keeps empty bins finite."""
    e, a = np.clip(expected, floor, None), np.clip(actual, floor, None)
    return float(np.sum((a - e) * np.log(a / e)))


def column_psi(reference: dict, values) -> float:
    values = pd.Series(values)
    if "levels" in reference:
        levels, now = reference["levels"], _shares(values)
        names = [*levels, *[v for v in now if v not in levels]]
        return psi([levels.get(n, 0) for n in names], [now.get(n, 0) for n in names])
    return psi(reference["share"], _numeric_share(values, np.asarray(reference["edges"])))


def drift_report(reference: dict, X: pd.DataFrame, scores) -> pd.DataFrame:
    rows = [("score", column_psi(reference["score"], scores))]
    rows += [(c, column_psi(reference[c], X[c])) for c in X if c in reference]
    report = pd.DataFrame(rows, columns=["column", "psi"]).sort_values("psi", ascending=False)
    report["status"] = np.select([report.psi >= ACT, report.psi >= WATCH], ["act", "watch"], "stable")
    return report.reset_index(drop=True)


def main() -> None:
    from .registry import model_metadata

    parser = argparse.ArgumentParser(description="Compare logged predictions with the training data.")
    parser.add_argument("log", help="JSON lines file written by the API (PREDICTION_LOG)")
    parser.add_argument("--model-uri", default="models:/credit-risk-sgc@champion")
    args = parser.parse_args()

    records = [json.loads(line) for line in Path(args.log).read_text().splitlines() if line]
    latest = records[-1].get("model_version") if records else None
    records = [r for r in records if r.get("model_version") == latest]  # models score differently
    if len(records) < MIN_ROWS:
        sys.exit(f"{len(records)} predictions logged, at least {MIN_ROWS} are needed")
    X = pd.DataFrame([r["features"] for r in records])
    scores = [r["default_probability"] for r in records]
    report = drift_report(model_metadata(args.model_uri)["reference"], X, scores)
    print(report.round(3).to_string(index=False))
    drifted = report[report.status == "act"]
    if len(drifted):
        sys.exit(f"drift: {', '.join(drifted.column)}. Check the source data, then retrain.")
    print("no drift")


if __name__ == "__main__":
    main()
