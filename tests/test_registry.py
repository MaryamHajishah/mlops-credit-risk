import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator, ClassifierMixin
from skops.io.exceptions import UntrustedTypesFoundException

from conftest import release as run
from credit_risk.registry import champion_version, load_pipeline
from credit_risk.train import EXPERIMENT

NAME = "credit-risk-sgc"


class Planted(ClassifierMixin, BaseEstimator):
    """A type that is not on the list in registry.py. Loading it would run code this project did not write."""

    loaded = False

    def __setstate__(self, state):
        Planted.loaded = True
        self.__dict__.update(state)

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.tile([0.0, 1.0], (len(X), 1))  # sends everybody to review, so it is easy to beat


@pytest.fixture
def planted_champion(workspace):
    """A champion whose own file says that its type may be trusted, as a tampered file would."""
    trusted = [f"{Planted.__module__}.{Planted.__qualname__}"]
    mlflow.set_experiment(EXPERIMENT)  # an earlier test leaves its own behind
    with mlflow.start_run():
        logged = mlflow.sklearn.log_model(
            Planted().fit(None),
            name="model",
            serialization_format="skops",
            skops_trusted_types=trusted,
            pip_requirements=[],
        )
    version = mlflow.register_model(logged.model_uri, NAME).version
    MlflowClient().set_registered_model_alias(NAME, "champion", version)
    Planted.loaded = False
    return str(version)


def test_mlflow_would_trust_the_list_inside_the_file(planted_champion):
    """The reason for load_pipeline. If this fails, MLflow changed and the next test proves less."""
    model = mlflow.sklearn.load_model(f"models:/{NAME}/{planted_champion}")
    assert type(model).__name__ == "Planted" and Planted.loaded


def test_promotion_refuses_a_champion_with_a_type_outside_the_list(workspace, planted_champion):
    with pytest.raises(UntrustedTypesFoundException, match="Planted"):
        run(workspace)
    assert not Planted.loaded
    assert champion_version(MlflowClient(), NAME, "champion") == planted_champion


def test_the_loader_accepts_the_models_this_project_trains(workspace):
    for kind in ("logistic_regression", "gradient_boosting"):
        result = run(workspace, kind)
        assert load_pipeline(f"models:/{NAME}/{result['version']}")["model"].classes_.tolist() == [0, 1]
