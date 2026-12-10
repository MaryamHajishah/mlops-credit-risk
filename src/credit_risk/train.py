"""Validate, train, evaluate, gate, register, promote. One call is one MLflow run."""

import argparse
import json
import logging
from pathlib import Path

import mlflow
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

from .config import Model, load_config
from .data import fingerprint, load
from .evaluate import cost_per_row, failed_gates, fairness_audit, metrics
from .explain import typical_applicant
from .monitor import build_reference
from .registry import TRUSTED_TYPES, promote_if_better
from .schema import CATEGORICAL, COLUMNS, NUMERIC, POSITIVE, TARGET
from .validate import DataValidationError, validate

EXPERIMENT = "credit-risk"
SOURCE_URL = "https://www.openml.org/d/31"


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
        estimator = LogisticRegression(**cfg.logistic_regression)
    else:
        estimator = GradientBoostingClassifier(random_state=0, **cfg.gradient_boosting)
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


def run(params_path: str | Path = "params.yaml", model_type: str | None = None) -> dict:
    cfg = load_config(params_path)
    if model_type:
        cfg.model.type = model_type
    (X_train, X_test, y_train, y_test), stats, sha, df = load_split(cfg)
    features = [c for c in COLUMNS if c not in cfg.features.exclude]
    threshold = cfg.costs.threshold

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=cfg.model.type) as active:
        mlflow.log_params(
            {
                "model_type": cfg.model.type,
                **cfg.model.hyperparameters(),
                **stats,
                "test_size": cfg.data.test_size,
                "random_state": cfg.data.random_state,
                "excluded": ",".join(cfg.features.exclude),
                "threshold": round(threshold, 4),
            }
        )
        mlflow.set_tag("dataset_sha256", sha)
        mlflow.log_input(
            mlflow.data.from_pandas(df, source=SOURCE_URL, targets=TARGET, name="german-credit"),
            context="training",
        )

        model = build_model(cfg.model, features).fit(X_train[features], y_train)
        proba = model.predict_proba(X_test[features])[:, 1]
        scores = metrics(y_test, proba, threshold, cfg.costs)
        audit = fairness_audit(X_test, y_test, proba, threshold)
        mlflow.log_metrics(scores)
        mlflow.log_table(audit, "fairness_audit.json")

        # Everything serving needs travels inside the model: threshold, features, drift reference, and
        # the typical applicant that decision reasons are measured against.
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
                "typical": typical,
            },
        )

        result = {"model": cfg.model.type, "run_id": active.info.run_id, **scores}
        result |= {"registered": False, "promoted": False, "version": None}
        failures = failed_gates(scores, cfg.gates)
        mlflow.set_tag("gate", "failed" if failures else "passed")
        if failures:
            result["reason"] = "gate failed: " + "; ".join(failures)
        else:
            name = cfg.promotion.registered_model
            version = mlflow.register_model(logged.model_uri, name).version
            client = MlflowClient()
            decision = promote_if_better(
                client,
                cfg.promotion,
                cfg.costs,
                version,
                X_test,
                y_test,
                cost_per_row(y_test, proba, threshold, cfg.costs),
            )
            client.set_model_version_tag(name, version, "decision", decision.reason)
            mlflow.log_metrics({f"vs_champion_{k}": v for k, v in decision.comparison.items()})
            result |= {"registered": True, "version": str(version)}
            result |= {"promoted": decision.promoted, "reason": decision.reason}
        mlflow.set_tag("decision", result["reason"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--model", help="override model.type from the params file")
    parser.add_argument("--out", help="append the result to this JSON lines file")
    args = parser.parse_args()
    logging.getLogger("mlflow").setLevel(logging.ERROR)  # keep the output to the decision
    result = run(args.params, args.model)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
    state = "promoted" if result["promoted"] else "registered" if result["registered"] else "rejected"
    print(
        f"{result['model']}: {state}. {result['reason']}\n"
        f"  roc_auc {result['roc_auc']:.3f}  brier_skill {result['brier_skill']:.3f}  "
        f"cost {result['cost']:.3f} (no model: {result['trivial_cost']:.3f})"
    )


if __name__ == "__main__":
    main()
