import json

import mlflow
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

import credit_risk.registry as registry
import credit_risk.select as select
import credit_risk.train as train
from conftest import release as run
from conftest import synthetic_frame
from credit_risk.config import load_config
from credit_risk.explain import typical_applicant
from credit_risk.export import export
from credit_risk.registry import champion_version, load_pipeline, model_metadata
from credit_risk.schema import FEATURES, PROTECTED
from credit_risk.train import load_split, main

NAME = "credit-risk-sgc"
WEAK = [*PROTECTED, "status"]  # a model without its best feature


def champion() -> str | None:
    return champion_version(MlflowClient(), NAME, "champion")


def gap_by_age(workspace) -> None:
    """Made-up data in which applicants under 26 ask for longer loans, whatever their outcome."""
    frame = synthetic_frame(1200)  # enough good applicants under 26 to judge both ratios
    young = frame["age"] < 26
    frame.loc[young, "duration"] = (frame.loc[young, "duration"] + 20).clip(upper=72)
    frame.to_csv(workspace.parent / "credit.csv", index=False)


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


def test_a_saving_without_evidence_on_the_training_rows_is_not_registered(workspace, monkeypatch):
    """The held-out cost passes its own gate, so only the new one can refuse the model."""
    luck = {"saving": 0.01, "low": -0.1, "high": 0.1, "confidence": 0.6}
    monkeypatch.setattr(train, "saving_over_no_model", lambda *_: luck)
    result = run(workspace)
    assert result["cost"] < result["trivial_cost"] and not result["registered"]
    assert result["outcome"] == "gate failed" and "only 0.60 of the resamples" in result["reason"]
    assert ";" not in result["reason"]


def test_an_approval_gap_is_a_warning_and_never_blocks(workspace):
    gap_by_age(workspace)
    result = run(workspace)
    assert result["registered"] and result["promoted"]
    warnings = result["development"]["fairness_warnings"]
    assert "age under 26: approval ratio among applicants" in warnings[0]
    assert warnings[-1] == "no fairer version of this model was searched"
    tags = MlflowClient().get_run(result["run_id"]).data.tags
    assert "below the target 0.80" in tags["fairness_warnings"] and tags["gate"] == "passed"


def test_a_calibration_warning_never_blocks(workspace, tmp_path, monkeypatch, capsys):
    """Half of the applicants under 26 get a bad outcome that their answers do not explain."""
    frame = synthetic_frame(1200)
    young = frame.index[frame["age"] < 26]
    frame.loc[young[::2], "class"] = "bad"
    frame.to_csv(workspace.parent / "credit.csv", index=False)
    out = tmp_path / "runs.jsonl"
    monkeypatch.setattr("sys.argv", ["train", "--promote", "--params", str(workspace), "--out", str(out)])
    main()
    result = json.loads(out.read_text())
    assert result["registered"] and result["promoted"]
    warnings = result["development"]["calibration_warnings"]
    (warning,) = (w for w in warnings if w.startswith("age under 26: observed"))
    assert "above the mean predicted risk" in warning and f"warning: {warning}" in capsys.readouterr().out
    tags = MlflowClient().get_run(result["run_id"]).data.tags
    assert warning in tags["calibration_warnings"] and tags["gate"] == "passed"


def test_age_is_not_an_input_of_a_model_trained_with_the_penalty(workspace, edit, tmp_path):
    gap_by_age(workspace)
    edit("selection.candidates", ["logistic_regression"])
    edit("fairness.penalties", [0, 1])
    path = tmp_path / "selection.json"
    choice = select.run(workspace, path)
    for row in choice["penalties"]:  # figures for which the rule gives 1, whatever it chose for this data
        row |= {"difference": 0, "standard_error": 0, "ratio_if_good": 0.5 + row["penalty"] / 3}
        row["chosen"] = row["penalty"] == 1
    path.write_text(json.dumps(choice | {"penalty": 1}))
    result = run(workspace, selection=path)
    assert result["penalty"] == 1 and result["registered"]
    warnings = result["development"]["fairness_warnings"]
    assert "no fairer version of this model was searched" not in warnings
    uri = f"models:/{NAME}@champion"
    model, inputs = load_pipeline(uri), set(FEATURES)
    assert set(model_metadata(uri)["features"]) == set(model.feature_names_in_) == inputs
    names = model["preprocess"].get_feature_names_out()
    assert model["model"].coef_.shape == (1, len(names)) and not [n for n in names if "__age" in n]
    one = synthetic_frame(1)
    young, old = (model.predict_proba(one.assign(age=age))[0, 1] for age in (20.0, 60.0))
    assert young == old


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


def test_the_share_of_resamples_in_the_settings_decides(workspace, monkeypatch):
    """Just under promotion.min_confidence is refused, and exactly that share is enough."""
    first, compare = run(workspace), registry.paired_bootstrap
    assert load_config(workspace).promotion.min_confidence == 0.90
    for confidence, outcome, winner in ((0.8999, "refused", "1"), (0.90, "promoted", "3")):
        fixed = {"confidence": confidence}
        monkeypatch.setattr(registry, "paired_bootstrap", lambda *a, fixed=fixed: compare(*a) | fixed)
        assert run(workspace)["outcome"] == outcome
        assert champion() == winner
    assert first["version"] == "1"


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
    (X_train, *_), *_ = load_split(load_config(workspace))
    assert row == typical_applicant(X_train[FEATURES])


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
