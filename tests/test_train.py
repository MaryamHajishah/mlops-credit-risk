import json

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from conftest import synthetic_frame
from credit_risk.config import load_config
from credit_risk.export import export
from credit_risk.registry import champion_version, model_metadata
from credit_risk.schema import FEATURES, PROTECTED
from credit_risk.train import load_split, run

NAME = "credit-risk-sgc"
WEAK = [*PROTECTED, "status"]  # a model without its best feature


def champion() -> str | None:
    return champion_version(MlflowClient(), NAME, "champion")


def versions() -> int:
    return len(MlflowClient().search_model_versions(f"name='{NAME}'"))


def test_first_model_to_pass_the_gates_becomes_champion(workspace):
    result = run(workspace)
    assert result["roc_auc"] > 0.80
    assert result["registered"] and result["promoted"]
    assert champion() == result["version"] == "1"


def test_the_model_predicts_the_probability_of_bad(workspace):
    run(workspace)
    model = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
    risky = synthetic_frame(1).assign(duration=72.0, status="< 0 DM")
    safe = synthetic_frame(1).assign(duration=4.0, status=">= 200 DM or salary for at least 1 year")
    assert model.predict_proba(risky)[0, 1] > 0.8
    assert model.predict_proba(safe)[0, 1] < 0.1


def test_protected_attributes_are_not_model_inputs(workspace):
    run(workspace)
    meta = model_metadata(f"models:/{NAME}@champion")
    assert set(meta["features"]) == set(FEATURES)
    assert not set(meta["features"]) & set(PROTECTED)
    model = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
    one = synthetic_frame(1)
    other = one.assign(age=70.0, personal_status_sex="female: single", foreign_worker="no")
    assert model.predict_proba(one)[0, 1] == model.predict_proba(other)[0, 1]


def test_the_test_rows_are_not_used_for_training(workspace, monkeypatch):
    fit, fitted_on = Pipeline.fit, set()

    def spy(self, X, y):
        fitted_on.update(X.index)
        return fit(self, X, y)

    monkeypatch.setattr(Pipeline, "fit", spy)
    run(workspace)
    (X_train, X_test, _, y_test), *_ = load_split(load_config(workspace))
    assert fitted_on == set(X_train.index) and not fitted_on & set(X_test.index)
    assert y_test.mean() == pytest.approx(0.30, abs=0.01)  # stratified


def test_baseline_is_blocked_by_the_gates(workspace):
    result = run(workspace, "baseline")
    assert not result["registered"] and "gate failed" in result["reason"]
    assert MlflowClient().search_registered_models() == []
    tags = MlflowClient().get_run(result["run_id"]).data.tags
    assert tags["gate"] == "failed"  # rejected runs stay visible in tracking


def test_a_copy_of_the_champion_is_registered_but_not_promoted(workspace):
    first, second = run(workspace), run(workspace)
    assert second["registered"] and not second["promoted"]
    assert champion() == first["version"] and versions() == 2


def test_a_worse_model_does_not_replace_the_champion(workspace, edit):
    first = run(workspace)
    edit("features.exclude", WEAK)
    edit("gates.min_brier_skill", 0.0)
    second = run(workspace)
    assert second["cost"] > first["cost"]
    assert second["registered"] and not second["promoted"]
    assert champion() == first["version"]


def test_a_clearly_better_model_replaces_the_champion(workspace, edit):
    edit("features.exclude", WEAK)
    edit("gates.min_brier_skill", 0.0)
    run(workspace)
    edit("features.exclude", list(PROTECTED))
    second = run(workspace)
    assert second["promoted"] and champion() == second["version"] == "2"
    tags = MlflowClient().get_model_version(NAME, "2").tags
    assert "beats champion v1" in tags["decision"]


def test_the_champion_is_scored_again_on_the_current_test_rows(workspace, edit):
    """A lucky split must not promote a worse model over the score the champion got on another split."""
    run(workspace)
    edit("data.random_state", 7)
    edit("features.exclude", WEAK)
    edit("gates.min_brier_skill", 0.0)
    second = run(workspace)
    assert not second["promoted"] and "does not beat champion v1" in second["reason"]


def test_a_registry_error_never_promotes(workspace, monkeypatch):
    first = run(workspace)

    def broken(*_, **__):
        raise MlflowException("registry is down")

    with monkeypatch.context() as m:
        m.setattr(MlflowClient, "get_registered_model", broken)
        with pytest.raises(MlflowException, match="registry is down"):
            run(workspace)
    assert champion() == first["version"]


def test_the_run_records_what_is_needed_to_reproduce_it(workspace):
    result = run(workspace)
    data = MlflowClient().get_run(result["run_id"])
    assert len(data.data.tags["dataset_sha256"]) == 64
    assert {"test_size", "random_state", "threshold", "C", "excluded"} <= set(data.data.params)
    assert data.inputs.dataset_inputs[0].dataset.name == "south-german-credit"


def test_export_writes_the_champion_and_its_version(workspace, tmp_path):
    result = run(workspace)
    release = export(dst=tmp_path / "model")
    assert release["version"] == result["version"] and release["run_id"] == result["run_id"]
    assert (tmp_path / "model" / "MLmodel").exists()
    assert model_metadata(str(tmp_path / "model"))["threshold"] == pytest.approx(1 / 6)


def test_export_scores_the_example_stored_with_the_model(workspace, tmp_path):
    run(workspace)
    export(dst=tmp_path / "model")
    example = json.loads((tmp_path / "model" / "serving_input_example.json").read_text())
    row = dict(zip(example["dataframe_split"]["columns"], example["dataframe_split"]["data"][0], strict=True))
    assert set(row) == set(FEATURES)  # the made-up typical applicant, never a real one from the data
    assert row == model_metadata(str(tmp_path / "model"))["typical"]


def test_export_without_an_example_fails_and_leaves_nothing_behind(workspace, tmp_path, monkeypatch):
    run(workspace)
    monkeypatch.setattr("credit_risk.export.EXAMPLE", "missing.json")
    with pytest.raises(ValueError, match="no missing.json"):
        export(dst=tmp_path / "model")
    assert not (tmp_path / "model").exists()


def test_export_refuses_to_replace_a_folder_it_did_not_write(workspace, tmp_path):
    run(workspace)
    (tmp_path / "precious").mkdir()
    (tmp_path / "precious" / "file.txt").write_text("keep me")
    with pytest.raises(ValueError, match="not an earlier export"):
        export(dst=tmp_path / "precious")
    assert (tmp_path / "precious" / "file.txt").exists()
