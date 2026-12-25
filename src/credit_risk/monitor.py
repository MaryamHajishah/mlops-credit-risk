"""Drift detection with the Population Stability Index (PSI), the usual measure in credit scoring.

PSI compares how values are spread over bins now with how they were spread in training.
Usual reading: below 0.10 stable, 0.10 to 0.25 watch, above 0.25 act.

The command looks at the latest predictions of the latest roll-out only. Old ones would dilute a shift, and
those of an earlier roll-out belong to another time, even if the same model came back.

Exit codes: 0 no drift, 1 act, 2 error, 3 watch, 4 too few predictions to say anything.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

WATCH, ACT = 0.10, 0.25
MIN_ROWS = 200  # with fewer rows PSI is mostly sampling noise
WINDOW = 400  # latest predictions that are looked at. More of them would hide a recent shift for longer
STABLE, ACTED, ERROR, WATCHED, TOO_FEW = range(5)  # exit codes


def _label(value) -> str:
    """1 and 1.0 are the same value. All digits count, or 1000001 and 1000002 would be one level."""
    return f"{value:.15g}" if isinstance(value, int | float) else str(value)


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
    """One row per model input and one for the score. A column that the model does not use is left out."""
    if missing := sorted(set(reference) - {"score"} - set(X)):
        raise ValueError(f"the predictions have no values for {', '.join(missing)}")
    rows = [("score", column_psi(reference["score"], scores))]
    rows += [(c, column_psi(reference[c], X[c])) for c in X if c in reference]
    report = pd.DataFrame(rows, columns=["column", "psi"]).sort_values("psi", ascending=False)
    report["status"] = np.select([report.psi >= ACT, report.psi >= WATCH], ["act", "watch"], "stable")
    return report.reset_index(drop=True)


def read_log(path: str | Path) -> list[dict]:
    records = []
    for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {number} of {path} is not complete JSON: {exc}") from exc
    return records


def latest_rollout(records: list[dict]) -> list[dict]:
    """The predictions of the model that was loaded last, since it was loaded.

    Roll-outs are ordered by the time the model was loaded and not by the lines of the file, because a
    request can be logged after the model that answered it was replaced. Going back in time, every earlier
    load of the same run counts too, which is a restart, until another run was in service. In A, B, A only
    the last A is left. Lines written before version 2.0.0 have no load time: there, a change of the model
    from one line to the next counts as a roll-out."""
    keyed, order = [], -1
    for i, r in enumerate(records):
        run = r.get("model_version"), r.get("model_run_id")
        if i == 0 or run != keyed[-1][1]:
            order += 1
        keyed.append((r.get("model_loaded_at") or f"{order:09d}", run))
    loads = sorted(set(keyed), reverse=True)
    current = set()
    for load in loads:
        if load[1] != loads[0][1]:
            break
        current.add(load)
    return [r for r, key in zip(records, keyed, strict=True) if key in current]


def window(records: list[dict], last: int, hours: float | None = None) -> list[dict]:
    """At most the `last` predictions, and only those of the last `hours` before the newest one."""
    records = sorted(records, key=lambda r: r.get("time", ""))
    if hours is not None and records:
        since = datetime.fromisoformat(records[-1]["time"]) - timedelta(hours=hours)
        records = [r for r in records if datetime.fromisoformat(r["time"]) >= since]
    return records[-last:]


def check(log: str | Path, uri: str, last: int = WINDOW, hours: float | None = None) -> int:
    """Print the report and return the exit code."""
    from .registry import model_metadata, model_run_id

    records = latest_rollout(read_log(log))
    recent = window(records, last, hours)
    if len(recent) < MIN_ROWS:
        print(
            f"too few predictions: {len(recent)} in the window of the latest roll-out, and {MIN_ROWS} "
            "are needed. This says nothing about drift"
        )
        return TOO_FEW
    made_by, run_id = recent[-1].get("model_run_id"), model_run_id(uri)
    if made_by and made_by != run_id:
        raise ValueError(
            f"the latest predictions are from model v{recent[-1].get('model_version')} of run {made_by}, "
            f"and {uri} is from run {run_id}. Pass the model that made them with --model-uri"
        )
    X = pd.DataFrame([r["features"] for r in recent])
    scores = [r["default_probability"] for r in recent]
    report = drift_report(model_metadata(uri)["reference"], X, scores)
    when = f", {recent[0]['time']} to {recent[-1]['time']}" if "time" in recent[0] else ""
    print(f"{len(recent)} of {len(records)} predictions of the latest roll-out, run {made_by}{when}")
    print(report.round(3).to_string(index=False))
    for status, code, advice in (
        ("act", ACTED, "Check the source data, then retrain"),
        ("watch", WATCHED, "A small shift: look again with more predictions"),
    ):
        if len(found := report[report.status == status]):
            print(f"{status}: {', '.join(found.column)}. {advice}")
            return code
    print("no drift")
    return STABLE


def main() -> None:
    from .registry import champion_uri

    parser = argparse.ArgumentParser(description="Compare the latest predictions with the training data.")
    parser.add_argument("log", help="JSON lines file written by the API (PREDICTION_LOG)")
    parser.add_argument("--params", default="params.yaml", help="names the champion to compare with")
    parser.add_argument("--model-uri", help="compare with this model instead")
    parser.add_argument("--last", type=int, default=WINDOW, help=f"predictions to look at (default {WINDOW})")
    parser.add_argument("--hours", type=float, help="and only those of the last hours")
    args = parser.parse_args()
    try:
        code = check(args.log, args.model_uri or champion_uri(args.params), args.last, args.hours)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = ERROR
    sys.exit(code)


if __name__ == "__main__":
    main()
