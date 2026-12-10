from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml

from credit_risk.schema import CATEGORICAL, COLUMNS, NUMERIC, TARGET

ROOT = Path(__file__).resolve().parents[1]


def synthetic_frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Valid rows under the real contract, with a learnable signal. No network, no real data.

    Long loans and an overdrawn account make `bad` likely, so a correct model must give the risky
    applicant a higher probability than the safe one.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.choice(levels, n) for c, levels in CATEGORICAL.items()})
    df["duration"] = rng.integers(4, 72, n)
    df["credit_amount"] = rng.integers(250, 18000, n)
    df["installment_commitment"] = rng.integers(1, 5, n)
    df["residence_since"] = rng.integers(1, 5, n)
    df["age"] = rng.integers(19, 75, n)
    df["existing_credits"] = rng.integers(1, 4, n)
    df["num_dependents"] = rng.integers(1, 3, n)
    risk = 0.06 * df["duration"] + 2.0 * (df["checking_status"] == "<0") + rng.normal(0, 0.6, n)
    df[TARGET] = np.where(risk > np.quantile(risk, 0.7), "bad", "good")
    df[list(NUMERIC)] = df[list(NUMERIC)].astype(float)
    return df[[*COLUMNS, TARGET]]


@pytest.fixture
def frame():
    return synthetic_frame()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A params file, a CSV and a private MLflow backend for one test."""
    synthetic_frame().to_csv(tmp_path / "credit.csv", index=False)
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    params["data"].update(path=str(tmp_path / "credit.csv"), sha256=None)
    params["model"]["type"] = "logistic_regression"  # a test that needs another model says so
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(params))
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    monkeypatch.chdir(tmp_path)
    return path


@pytest.fixture
def edit(workspace):
    """edit("model.logistic_regression.C", 1e-4) changes one setting in the workspace params file."""

    def _edit(key: str, value) -> None:
        params = yaml.safe_load(workspace.read_text())
        *parents, last = key.split(".")
        node = params
        for part in parents:
            node = node[part]
        node[last] = value
        workspace.write_text(yaml.safe_dump(params))

    return _edit
