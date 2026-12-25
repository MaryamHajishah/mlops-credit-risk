"""Validate, train one model, evaluate it and check the gates. One call is one MLflow run.

Without --promote and without a selection file this is an experiment: it is logged, and it cannot register a
model or move the champion alias. Only a release registers a model and compares it with the champion.
"""

import argparse
import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import sklearn
import skops
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config, Model, load_config
from .data import SOURCE_PAGE, fingerprint, load
from .evaluate import (
    YOUNG,
    action_cost,
    assess,
    calibration_warnings,
    failed_gates,
    fairness_audit,
    fairness_warnings,
    mark_candidate,
    mark_penalty,
    mean_cost_per_row,
    out_of_fold,
    saving_over_no_model,
    share,
)
from .explain import answer_distributions, typical_applicant
from .monitor import build_reference
from .penalty import MAX_ITER, METHOD, fit_penalised
from .registry import (
    TRUSTED_TYPES,
    champion_version,
    open_model,
    promote_if_better,
    recipe_sha256,
    summary,
)
from .schema import CATEGORICAL, COLUMNS, NUMERIC, POSITIVE, TARGET
from .validate import DataValidationError, validate

EXPERIMENT = "credit-risk"


def build_model(cfg: Model, features: list[str]) -> Pipeline:
    """Preprocessing lives inside the model, so serving applies exactly what training applied."""
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), [c for c in NUMERIC if c in features]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in CATEGORICAL if c in features]),
        ]
    )
    if cfg.type == "baseline":
        estimator = DummyClassifier(strategy="prior")
    elif cfg.type == "logistic_regression":
        estimator = LogisticRegression(**cfg.hyperparameters())
    else:
        estimator = GradientBoostingClassifier(random_state=0, **cfg.hyperparameters())
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def load_split(cfg):
    """Load, check and split the data. The same config always gives the same held-out rows."""
    df = load(cfg.data.path)
    stats = validate(df)
    sha = fingerprint(df)
    if cfg.data.sha256 and sha != cfg.data.sha256:
        raise DataValidationError(f"dataset changed: expected sha256 {cfg.data.sha256}, got {sha}")
    X, y = df[COLUMNS], (df[TARGET] == POSITIVE).astype(int)
    split = train_test_split(
        X, y, test_size=cfg.data.test_size, random_state=cfg.data.random_state, stratify=y
    )
    return split, stats, sha, df


def fitter(cfg: Model, applicants: pd.DataFrame, features: list[str], penalty: float | None = None):
    """A function that fits this model on rows of `applicants`. Age is looked up for the penalty only."""

    def fit(X: pd.DataFrame, y: pd.Series) -> Pipeline:
        model = build_model(cfg, features)
        if penalty is None:
            return model.fit(X, y)
        return fit_penalised(model, X, y, applicants.loc[X.index, "age"] < YOUNG, penalty)

    return fit


def chosen_model(path: str | Path, cfg: Config, sha: str) -> tuple[str, float | None]:
    """The model type and penalty that credit_risk.select chose, or an error if the file is not a complete
    and consistent answer to these settings and this data.

    The penalty is None if no fairer version was searched, which is the case for every type but logistic
    regression."""
    if not Path(path).exists():
        raise ValueError(f"{path} is missing: run `python -m credit_risk.select` first")
    choice = json.loads(Path(path).read_text())
    if choice["dataset_sha256"] != sha:
        raise ValueError(f"{path} was made with other data: run `python -m credit_risk.select` again")
    if choice["settings"] != cfg.selection_settings():
        raise ValueError(f"{path} was made with other settings: run `python -m credit_risk.select` again")

    def one(rows: list[dict], key: str, allowed: list, rule):
        """The chosen row, which must be the only one, and the one that the rule gives for these figures."""
        if [row.get(key) for row in rows] != allowed:
            raise ValueError(f"{path} compares {[r.get(key) for r in rows]} and not each {key} of {allowed}")
        marked = [row[key] for row in rows if row.get("chosen") is True]
        try:
            eligible = rule(pd.DataFrame(rows)).query("chosen")[key].tolist()
        except KeyError as exc:
            raise ValueError(f"{path} has a {key} without {exc}") from exc
        if len(marked) != 1 or marked != eligible:
            raise ValueError(f"{path} marks the {key} {marked}, and the rule gives {eligible}")
        return marked[0]

    kind = one(choice["candidates"], "candidate", cfg.selection.candidates, mark_candidate)
    penalty, target = None, cfg.fairness.target_ratio
    if kind == "logistic_regression":
        rows = choice["penalties"]
        penalty = one(rows, "penalty", cfg.fairness.penalties, lambda table: mark_penalty(table, target))
    elif choice["penalties"]:
        raise ValueError(f"{path} has a penalty search for {kind}, which has no penalty")
    if (choice["chosen"], choice["penalty"]) != (kind, penalty):
        said = f"{choice['chosen']} with penalty {choice['penalty']}"
        raise ValueError(f"{path} names {said}, and its tables say {kind} with penalty {penalty}")
    return kind, penalty


def recipe_of(cfg: Config, features: list[str], penalty: float | None, sha: str) -> dict:
    """Everything that decides which model comes out. Out-of-fold figures belong to a recipe."""
    settings = cfg.model.hyperparameters()
    if penalty is not None:  # penalty.py has its own optimiser, so scikit-learn's limit would be untrue
        settings = {"C": settings["C"], "optimizer": METHOD, "max_iter": MAX_ITER}
    return {
        "model": cfg.model.type,
        "settings": settings,
        "penalty": penalty,
        "features": features,
        "threshold": cfg.costs.threshold,
        "dataset_sha256": sha,
        "test_size": cfg.data.test_size,
        "random_state": cfg.data.random_state,
    }


def develop(cfg: Config, fit, X, y, features: list[str], recipe: dict) -> dict:
    """Out-of-fold figures of a recipe on the training rows: the held-out rows have too few applicants under
    26. Each group figure is a warning and not a gate. They describe the recipe and stay with it."""
    folds = (cfg.selection.folds, cfg.selection.repeats, cfg.data.random_state)
    unseen, threshold = out_of_fold(fit, X[features], y, *folds), cfg.costs.threshold
    audit = fairness_audit(X, y, unseen, threshold)
    return {
        "recipe_sha256": recipe_sha256(recipe),
        "rows": len(X),
        "folds": list(folds),
        "saving": saving_over_no_model(y, mean_cost_per_row(y, unseen, threshold, cfg.costs), cfg.costs),
        "fairness": json.loads(audit.to_json(orient="records")),
        "fairness_warnings": fairness_warnings(
            audit, cfg.fairness.target_ratio, recipe["penalty"] is not None
        ),
        "calibration_warnings": calibration_warnings(audit),
    }


def run(
    params_path: str | Path = "params.yaml",
    model_type: str | None = None,
    selection: str | Path | None = None,
    promote: bool | None = None,
) -> dict:
    """Train model_type, or the model and penalty in the selection file, or the one in the params file.

    promote=None means: a release for the model of the selection file, and an experiment for any other. Every
    figure in the result is that of the stored file, opened again, and not of the model in memory."""
    cfg = load_config(params_path)
    promote = selection is not None if promote is None else promote
    if model_type:
        cfg.model.type = model_type
    (X_train, X_test, y_train, y_test), stats, sha, df = load_split(cfg)
    penalty = None
    if selection:
        cfg.model.type, penalty = chosen_model(selection, cfg, sha)
    features = [c for c in COLUMNS if c not in cfg.features.exclude]
    threshold = cfg.costs.threshold
    recipe = recipe_of(cfg, features, penalty, sha)
    client, target = MlflowClient(), cfg.promotion

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=cfg.model.type) as active:
        mlflow.log_params(
            {
                "model_type": cfg.model.type,
                **recipe["settings"],
                **stats,
                "test_size": cfg.data.test_size,
                "random_state": cfg.data.random_state,
                "excluded": ",".join(cfg.features.exclude),
                "threshold": round(threshold, 4),
                "penalty": penalty,
                "purpose": "release" if promote else "experiment",
            }
        )
        mlflow.set_tag("dataset_sha256", sha)
        mlflow.log_input(
            mlflow.data.from_pandas(df, source=SOURCE_PAGE, targets=TARGET, name="south-german-credit"),
            context="training",
        )
        fit = fitter(cfg.model, X_train, features, penalty)
        development = develop(cfg, fit, X_train, y_train, features, recipe)
        mlflow.log_dict(development, "development.json")

        # Everything serving needs travels inside the model: threshold, features, drift reference, and
        # the distribution of each answer that decision reasons are measured against. The recipe and its
        # out-of-fold figures travel with it too, so no later report borrows those of another model.
        model = fit(X_train[features], y_train)
        train_scores = pd.Series(model.predict_proba(X_train[features])[:, 1])
        typical = typical_applicant(X_train[features])
        logged = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_test[features], model.predict_proba(X_test[features])),
            # Made-up applicant (medians and most frequent answers), so no real person's data is stored
            # in the model. Export checks that this request can still be scored.
            input_example=pd.DataFrame([typical])[features],
            pyfunc_predict_fn="predict_proba",
            serialization_format="skops",
            skops_trusted_types=TRUSTED_TYPES,
            pip_requirements=[f"{m.__name__}=={m.__version__}" for m in (mlflow, pd, skops)]
            + [f"scikit-learn=={sklearn.__version__}"],
            metadata={
                "threshold": threshold,
                "features": features,
                "reference": build_reference(X_train[features], train_scores),
                "distributions": answer_distributions(X_train[features]),
                "recipe": recipe,
                "development": development,
            },
        )
        challenger = open_model(logged.model_uri)
        if not np.array_equal(
            challenger.decide(X_test)["score"], model.predict_proba(X_test[features])[:, 1]
        ):
            raise RuntimeError("the stored model does not give the scores of the model that was fitted")
        scores = assess(challenger, X_test, y_test, cfg.costs)
        held_out = saving_over_no_model(
            y_test, action_cost(y_test, challenger.decide(X_test)["review"], cfg.costs), cfg.costs
        )
        mlflow.log_metrics({k: v for k, v in scores.items() if not isinstance(v, str)})
        savings = {"training": development["saving"], "held_out": held_out}
        for rows, values in savings.items():
            mlflow.log_metrics({f"vs_no_model_{rows}_{k}": v for k, v in values.items()})

        # The gate uses the training rows: 200 held-out rows are too few to show a saving of this size.
        failures = failed_gates(scores | {"saving_confidence": savings["training"]["confidence"]}, cfg.gates)
        warnings = (development["fairness_warnings"], development["calibration_warnings"])
        mlflow.set_tag("gate", "failed" if failures else "passed")
        mlflow.set_tag("fairness_warnings", "; ".join(warnings[0]) or "none")
        mlflow.set_tag("calibration_warnings", "; ".join(warnings[1]) or "none")

        gate, incumbent, winner = "gate failed: " + "; ".join(failures), None, None
        if not promote:
            outcome = "experiment"
            reason = f"{gate if failures else 'passes the gates'}. Not registered, not compared"
        else:
            current = champion_version(client, target.registered_model, target.alias)
            if current is not None:
                incumbent = open_model(f"models:/{target.registered_model}/{current}", current)
            winner = incumbent
            if failures:
                outcome, reason = "gate failed", gate
            else:
                version = str(mlflow.register_model(logged.model_uri, target.registered_model).version)
                challenger = open_model(f"models:/{target.registered_model}/{version}", version)
                decision = promote_if_better(client, target, cfg.costs, challenger, incumbent, X_test, y_test)
                outcome, reason = decision.outcome, decision.reason
                winner = incumbent if outcome == "refused" else challenger
                client.set_model_version_tag(target.registered_model, version, "decision", reason)
                mlflow.log_metrics({f"vs_champion_{k}": v for k, v in decision.comparison.items()})
        mlflow.set_tags({"decision": reason, "outcome": outcome})

    def described(stored):
        return stored and summary(stored, X_test, y_test, cfg.costs)

    return {
        "model": cfg.model.type,
        "run_id": active.info.run_id,
        **scores,
        "registered": bool(challenger.version),
        "promoted": outcome in ("first release", "promoted"),
        "version": challenger.version or None,
        "outcome": outcome,
        "reason": reason,
        "penalty": penalty,
        "recipe": recipe,
        "saving_over_no_model": savings,
        "development": development,
        "incumbent": described(incumbent),
        "challenger": described(challenger),
        "winner": described(winner),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", help="override model.type from the params file")
    source.add_argument("--selection", help="train the model chosen in this file from credit_risk.select")
    parser.add_argument(
        "--promote",
        action=argparse.BooleanOptionalAction,
        help="register the model and compare it with the champion. Default: only with --selection",
    )
    parser.add_argument("--out", help="append the result to this JSON lines file")
    args = parser.parse_args()
    logging.getLogger("mlflow").setLevel(logging.ERROR)  # keep the output to the decision
    result = run(args.params, args.model, args.selection, args.promote)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
    print(
        f"{result['model']}: {result['outcome']}. {result['reason']}\n"
        f"  this model, held out: roc_auc {result['roc_auc']:.3f}  brier_skill {result['brier_skill']:.3f}  "
        f"cost {result['cost']:.3f} (no model: {result['trivial_cost']:.3f})"
    )
    for name in ("training", "held_out"):
        saving = result["saving_over_no_model"][name]
        print(
            f"  saving over no model, {name.replace('_', ' ')}: {saving['saving']:+.3f} "
            f"({saving['low']:+.3f} to {saving['high']:+.3f}), "
            f"positive in {share(saving['confidence'])} of the resamples"
        )
    if winner := result["winner"]:
        cost = winner["held_out"]["cost"]
        print(f"  champion now: v{winner['version']} of run {winner['run_id']}, held-out cost {cost:.3f}")
    for warning in result["development"]["fairness_warnings"] + result["development"]["calibration_warnings"]:
        print(f"  warning: {warning}")


if __name__ == "__main__":
    main()
