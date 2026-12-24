"""Choose a candidate, and a penalty for a fairer one, on the training rows. The held-out rows are not used.

Every candidate is scored on the same folds, and each applicant's cost is averaged over the repeats. The best
candidate has the lowest mean cost. The simplest one whose mean paired difference to the best is at most one
standard error of that difference is chosen (record 0019).

If that is the logistic regression, the penalties for equal opportunity by age are compared on the same folds.
Among those within one standard error of the cheapest, the smallest one that reaches the target ratio among
good applicants is chosen, or else the one with the highest ratio (record 0021).

The repeats score the same applicants again, so 50 folds are not 50 independent results. The standard error
is therefore taken over applicants, after averaging, and not over folds.
"""

import argparse
import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import Config, load_config
from .evaluate import attribute_ratio, fairness_audit, mean_cost_per_row, out_of_fold
from .schema import COLUMNS
from .train import EXPERIMENT, fitter, load_split


def unseen_proba(cfg: Config, kind: str, X: pd.DataFrame, y: pd.Series, penalty: float | None = None):
    """Out-of-fold default probabilities of one candidate. X has all columns; the excluded ones stay out."""
    features = [c for c in COLUMNS if c not in cfg.features.exclude]
    fit = fitter(cfg.model.model_copy(update={"type": kind}), X, features, penalty)
    folds = (cfg.selection.folds, cfg.selection.repeats, cfg.data.random_state)
    return out_of_fold(fit, X[features], y, *folds)


def compare(costs: list[np.ndarray]) -> pd.DataFrame:
    """Mean cost, and the paired difference to the lowest one with its standard error over applicants."""
    best = min(costs, key=np.mean)
    differences = [cost - best for cost in costs]
    return pd.DataFrame(
        {
            "cost": [float(cost.mean()) for cost in costs],
            "difference": [float(d.mean()) for d in differences],
            "standard_error": [float(d.std(ddof=1) / np.sqrt(len(d))) for d in differences],
        }
    )


def choose(costs: dict[str, np.ndarray], simplest_first: list[str]) -> pd.DataFrame:
    """One row per candidate, simplest first. The order of `costs` has no effect."""
    table = compare([costs[kind] for kind in simplest_first])
    table.insert(0, "candidate", simplest_first)
    within = table["difference"] <= table["standard_error"]  # always true for the best itself
    table["chosen"] = table.index == within.idxmax()  # the first, so the simplest
    return table


def choose_penalty(table: pd.DataFrame, target: float) -> pd.DataFrame:
    """Mark the chosen row. The table lists the penalties in rising order."""
    within = table[table["difference"] <= table["standard_error"]]
    reached = within[within["ratio_if_good"] >= target]
    # A ratio that cannot be judged counts as the lowest, so without any ratio the smallest penalty is taken.
    chosen = reached.index[0] if len(reached) else within["ratio_if_good"].fillna(-1).idxmax()
    return table.assign(chosen=table.index == chosen)


def penalties(cfg: Config, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Cost, ranking and approval ratios of the logistic regression for each penalty."""
    values, attribute = cfg.fairness.penalties, cfg.fairness.attribute
    probas = [unseen_proba(cfg, "logistic_regression", X, y, value) for value in values]
    table = compare([mean_cost_per_row(y, p, cfg.costs.threshold, cfg.costs) for p in probas])
    table.insert(0, "penalty", values)
    audits = [fairness_audit(X, y, p, cfg.costs.threshold) for p in probas]
    table["roc_auc"] = [float(np.mean([roc_auc_score(y, one) for one in p.T])) for p in probas]
    table["ratio"] = [attribute_ratio(audit, attribute, "ratio") for audit in audits]
    table["ratio_if_good"] = [attribute_ratio(audit, attribute) for audit in audits]
    return choose_penalty(table, cfg.fairness.target_ratio)


def records(table: pd.DataFrame) -> list[dict]:
    """Rows as plain JSON values, with null for a ratio that cannot be judged."""
    return table.astype(object).where(table.notna(), None).to_dict("records")


def run(params_path: str | Path = "params.yaml", out: str | Path = "dist/selection.json") -> dict:
    cfg = load_config(params_path)
    (X, _, y, _), _, sha, _ = load_split(cfg)
    probas = {kind: unseen_proba(cfg, kind, X, y) for kind in cfg.selection.candidates}
    costs = {kind: mean_cost_per_row(y, p, cfg.costs.threshold, cfg.costs) for kind, p in probas.items()}
    candidates = choose(costs, cfg.selection.candidates)
    chosen, penalty, search = candidates.loc[candidates["chosen"], "candidate"].item(), None, None
    if chosen == "logistic_regression":
        search = penalties(cfg, X, y)
        penalty = float(search.loc[search["chosen"], "penalty"].item())
    result = {
        "chosen": chosen,
        "penalty": penalty,  # None: no fairer version was searched
        "applicants": len(X),
        "dataset_sha256": sha,
        "settings": cfg.selection_settings(),
        "candidates": records(candidates),
        "penalties": [] if search is None else records(search),
    }

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="selection"):
        mlflow.log_params(cfg.selection.model_dump() | {"random_state": cfg.data.random_state})
        mlflow.set_tags({"dataset_sha256": sha, "chosen": chosen, "penalty": penalty})
        for row in result["candidates"]:
            mlflow.log_metrics({f"{row['candidate']}_{k}": row[k] for k in ("cost", "difference")})
        mlflow.log_dict(result, "selection.json")  # both tables

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def show(rows: list[dict]) -> str:
    table = pd.DataFrame(rows)
    table["chosen"] = table["chosen"].map({True: "yes", False: ""})
    formats = {"penalty": "{:g}".format}
    return table.to_string(index=False, float_format="{:.3f}".format, formatters=formats, na_rep="too small")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default="dist/selection.json", help="write the choice to this JSON file")
    args = parser.parse_args()
    logging.getLogger("mlflow").setLevel(logging.ERROR)  # keep the output to the decision
    result = run(args.params, args.out)
    print(f"Cost per applicant, cross-validated on the {result['applicants']} training rows")
    print(show(result["candidates"]))
    if result["penalties"]:
        print("\nPenalty on the gap by age, on the same folds")
        print(show(result["penalties"]))


if __name__ == "__main__":
    main()
