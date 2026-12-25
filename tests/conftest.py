from pathlib import Path

import mlflow
import pytest
import yaml

from credit_risk import train
from credit_risk.demo import synthetic_frame

ROOT = Path(__file__).resolve().parents[1]


def release(params, model_type=None, selection=None) -> dict:
    """A run that may register its model and replace the champion. A plain train.run() is an experiment."""
    return train.run(params, model_type, selection, promote=True)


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
    params["selection"].update(folds=3, repeats=2)  # enough to test the rules, and quick
    params["model"]["gradient_boosting"]["n_estimators"] = 20
    params["fairness"]["penalties"] = [0, 0.3]
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(params))
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(None)  # the same database, whatever an earlier test has set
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
