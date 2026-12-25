"""Every place that names or describes the released model agrees with the exported file: the manifest, the
audit, the summary of CI and the API, whatever happened in the comparison before it."""

import json
import re
import sys

import mlflow
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

import credit_risk.audit as audit
import credit_risk.release as release
import credit_risk.select as select
import credit_risk.serve as serve
import credit_risk.train as train
from conftest import ROOT, synthetic_frame
from credit_risk.config import load_config
from credit_risk.evaluate import action_cost
from credit_risk.export import export
from credit_risk.registry import champion_version, open_model
from credit_risk.schema import FEATURES, PROTECTED

sys.path.insert(0, str(ROOT / "scripts"))
import check_results  # noqa: E402

NAME = "credit-risk-sgc"
WEAK = [*PROTECTED, "status"]


def champion(name=NAME, alias="champion") -> str | None:
    return champion_version(MlflowClient(), name, alias)


class Pipeline:
    """The commands of the Makefile, with every file in one temporary folder."""

    def __init__(self, workspace, edit, folder, monkeypatch, capsys):
        self.params, self.edit, self.folder, self.capsys = workspace, edit, folder, capsys
        self.selection, self.runs = folder / "my-selection.json", folder / "my-runs.jsonl"  # not the defaults
        self.model, self.manifest = folder / "model", folder / "manifest.json"
        self.monkeypatch = monkeypatch
        edit("selection.candidates", ["logistic_regression"])
        edit("gates.min_brier_skill", 0.0)
        edit("gates.min_saving_confidence", 0.5)

    def pipeline(self, exclude=PROTECTED) -> dict:
        self.edit("features.exclude", list(exclude))
        self.choice = select.run(self.params, self.selection)
        self.last = train.run(self.params, selection=self.selection)
        self.runs.write_text(json.dumps(self.last) + "\n")
        return self.last

    def report(self) -> dict:
        """Export the champion, and check that everything says the same about it."""
        exported = export(dst=self.model, params=self.params)
        manifest = release.write_manifest(self.model, self.runs, self.params, self.manifest)
        artifact = open_model(str(self.model), exported["version"])
        cfg = load_config(self.params)
        (_, held_out, _, outcomes), *_ = train.load_split(cfg)
        actions = artifact.decide(held_out)
        cost = action_cost(outcomes, actions["review"], cfg.costs).mean()

        winner = manifest["winner"]
        assert winner["run_id"] == artifact.run_id == exported["run_id"]
        assert winner["version"] == champion() and winner["threshold"] == artifact.threshold
        assert winner["held_out"]["cost"] == pytest.approx(cost)

        self.monkeypatch.setattr(audit, "development_report", lambda *_: None)  # tested in test_audit.py
        self.capsys.readouterr()
        audit.run(self.params, self.selection, model=self.model)
        audited = self.capsys.readouterr().out
        assert f"RELEASED MODEL: {NAME} v{artifact.version} of run {artifact.run_id}" in audited
        (shown,) = re.findall(r"^released model at 1/6\s+([\d.]+)", audited, re.M)
        assert shown == f"{cost:.3f}"
        self.audited = audited

        summary = check_results.summary(self.choice, [self.last], manifest)
        columns = re.search(r"^\|  \| (.*) \|$", summary, re.M)[1].split(" | ")
        ids = re.search(r"^\| training run \| (.*) \|$", summary, re.M)[1].split(" | ")
        assert dict(zip(columns, ids, strict=True))["winner"] == f"`{artifact.run_id}`"

        for uri in (str(self.model), f"models:/{NAME}@champion"):  # in the image, and beside the registry
            self.monkeypatch.setattr(serve, "store", serve.ModelStore(uri, 60))
            api = TestClient(serve.app)
            assert api.get("/ready").json()["model_run_id"] == artifact.run_id
            few = len(held_out) if uri == str(self.model) else 5  # the same code runs behind the registry
            bodies = held_out[FEATURES][:few].to_dict("records")
            for body, one in zip(bodies, actions[:few].itertuples(), strict=True):
                answer = api.post("/predict", json=body).json()
                assert answer["model_run_id"] == artifact.run_id
                assert answer["default_probability"] == one.score
                assert answer["decision"] == ("review" if one.review else "approve")
        return manifest


@pytest.fixture
def steps(workspace, edit, tmp_path, monkeypatch, capsys):
    return Pipeline(workspace, edit, tmp_path, monkeypatch, capsys)


def test_a_first_release(steps):
    result = steps.pipeline()
    manifest = steps.report()
    assert (manifest["outcome"], manifest["incumbent"]) == ("first release", None)
    assert manifest["winner"]["run_id"] == manifest["challenger"]["run_id"] == result["run_id"]
    assert ": the same recipe as the released model" in steps.audited


def test_a_challenger_that_fails_a_gate(steps):
    first = steps.pipeline()
    steps.edit("gates.min_roc_auc", 0.99)
    second = steps.pipeline(WEAK)
    manifest = steps.report()
    assert manifest["outcome"] == "gate failed" and "below 0.99" in manifest["reason"]
    assert manifest["winner"]["run_id"] == manifest["incumbent"]["run_id"] == first["run_id"]
    assert manifest["challenger"]["run_id"] == second["run_id"] and not manifest["challenger"]["version"]


def test_a_tie_keeps_the_champion(steps):
    first, second = steps.pipeline(), steps.pipeline()
    manifest = steps.report()
    assert manifest["outcome"] == "refused" and "saves +0.000" in manifest["reason"]
    assert manifest["winner"]["run_id"] == first["run_id"] != second["run_id"]


def test_a_weaker_challenger_lends_nothing_to_the_winner(steps):
    first = steps.pipeline()
    steps.report()
    before = {p.name: p.read_bytes() for p in steps.model.iterdir()}
    second = steps.pipeline(WEAK)
    manifest = steps.report()
    assert manifest["outcome"] == "refused" and second["cost"] > first["cost"]
    assert {p.name: p.read_bytes() for p in steps.model.iterdir()} == before
    winner, challenger = manifest["winner"], manifest["challenger"]
    assert (winner["run_id"], challenger["run_id"]) == (first["run_id"], second["run_id"])
    assert winner["held_out"]["actions_sha256"] != challenger["held_out"]["actions_sha256"]
    # The out-of-fold figures belong to the recipe that gave them.
    assert winner["development"] == first["development"] != second["development"]
    assert winner["development"]["recipe_sha256"] == winner["recipe_sha256"] != challenger["recipe_sha256"]
    assert "NOT the released model" in steps.audited


def test_a_stronger_challenger(steps):
    first, second = steps.pipeline(WEAK), steps.pipeline()
    manifest = steps.report()
    assert manifest["outcome"] == "promoted" and manifest["incumbent"]["run_id"] == first["run_id"]
    assert manifest["winner"]["run_id"] == second["run_id"]


def test_a_roll_back(steps):
    first, _ = steps.pipeline(WEAK), steps.pipeline()
    MlflowClient().set_registered_model_alias(NAME, "champion", "1")
    manifest = steps.report()
    assert manifest["outcome"] == release.BY_HAND and manifest["challenger"] is None
    assert manifest["winner"]["run_id"] == first["run_id"]


def test_another_recipe_that_was_promoted_by_hand_stays_the_winner_after_a_refusal(steps):
    """The order in which the audit once described the refused model as the released one."""
    steps.pipeline(WEAK)
    steps.edit("features.exclude", list(PROTECTED))
    other = train.run(steps.params, promote=True)
    assert other["promoted"] and other["penalty"] is None  # no selection, so no penalty: another recipe
    third = steps.pipeline(WEAK)
    assert third["outcome"] == "refused" and champion() == other["version"] == "2"
    manifest = steps.report()
    assert manifest["winner"]["run_id"] == manifest["incumbent"]["run_id"] == other["run_id"]
    assert manifest["winner"]["recipe"] == other["recipe"] != third["recipe"]


def test_plain_training_is_an_experiment(steps):
    first = steps.pipeline(WEAK)
    steps.edit("features.exclude", list(PROTECTED))
    better = train.run(steps.params)
    assert better["outcome"] == "experiment" and better["cost"] < first["cost"]
    assert not better["registered"] and not better["promoted"] and champion() == "1"
    assert len(MlflowClient().search_model_versions(f"name='{NAME}'")) == 1
    assert mlflow.get_run(better["run_id"]).data.tags["outcome"] == "experiment"  # and it stays visible


def test_a_model_without_a_recipe_borrows_no_figures(steps, monkeypatch):
    """The model of version 1 was stored before recipes were."""
    steps.pipeline()
    export(dst=steps.model, params=steps.params)
    path = steps.model / "MLmodel"
    text = path.read_text()
    assert text.count("\n  recipe:") == text.count("\n  development:") == 1
    path.write_text(text.replace("\n  recipe:", "\n  old_recipe:").replace("\n  development:", "\n  old:"))
    steps.runs.unlink()
    winner = release.manifest(steps.model, steps.runs, steps.params)["winner"]
    assert winner["recipe"] == winner["development"] == winner["recipe_sha256"] == release.UNAVAILABLE
    monkeypatch.setattr(audit, "development_report", lambda *_: None)
    steps.capsys.readouterr()
    audit.run(steps.params, steps.selection, model=steps.model)
    assert "stored without its recipe, so nothing below is claimed for it" in steps.capsys.readouterr().out


def test_the_manifest_refuses_files_that_the_last_run_did_not_name(steps):
    steps.pipeline()
    export(dst=steps.model, params=steps.params)
    (steps.model / "extra.txt").write_text("not part of the model")
    with pytest.raises(ValueError, match="differs from the winner of the last run: artifact_sha256"):
        release.manifest(steps.model, steps.runs, steps.params)
    with pytest.raises(ValueError, match="outside the model folder"):
        release.write_manifest(steps.model, steps.runs, steps.params, steps.model / "manifest.json")


def test_two_registered_names_live_beside_each_other(steps, workspace):
    first = steps.pipeline(WEAK)
    steps.edit("promotion.registered_model", "credit-risk-next")
    second = steps.pipeline()
    assert second["outcome"] == "first release"
    assert export(dst=steps.model, params=workspace)["run_id"] == second["run_id"]
    assert release.manifest(steps.model, steps.runs, workspace)["registered_model"] == "credit-risk-next"
    steps.edit("promotion.registered_model", NAME)
    assert export(dst=steps.folder / "first", params=workspace)["run_id"] == first["run_id"]
    with pytest.raises(ValueError, match="has credit-risk-next"):
        release.manifest(steps.model, steps.runs, workspace)


def test_another_alias_reaches_export_and_serving(steps, workspace, monkeypatch):
    steps.edit("promotion.alias", "live")
    result = steps.pipeline()
    assert champion(alias="champion") is None and champion(alias="live") == "1"
    assert export(dst=steps.model, params=workspace)["run_id"] == result["run_id"]
    monkeypatch.chdir(workspace.parent)  # the API reads name and alias from the params.yaml beside it
    monkeypatch.setattr(serve, "store", serve.ModelStore(None, 60))
    assert TestClient(serve.app).get("/ready").json()["model_run_id"] == result["run_id"]


@pytest.mark.parametrize("fault", ["download", "example", "another run"])
def test_a_failed_export_leaves_the_earlier_one_in_place(steps, workspace, monkeypatch, fault):
    first = steps.pipeline(WEAK)
    export(dst=steps.model, params=workspace)
    before = {p.name: p.read_bytes() for p in steps.model.iterdir()}
    steps.pipeline()

    def broken(*_, **__):
        raise OSError("no")

    if fault == "download":
        monkeypatch.setattr(mlflow.artifacts, "download_artifacts", broken)
    elif fault == "example":
        monkeypatch.setattr("credit_risk.export.check_example", broken)
    else:
        monkeypatch.setattr("credit_risk.registry.model_run_id", lambda _: "other")
    with pytest.raises((OSError, ValueError)):
        export(dst=steps.model, params=workspace)
    monkeypatch.undo()
    assert {p.name: p.read_bytes() for p in steps.model.iterdir()} == before
    assert open_model(str(steps.model)).run_id == first["run_id"]
    assert not [p for p in steps.folder.iterdir() if p.name.startswith(".model-")]  # nothing half finished


@pytest.mark.parametrize("figure", ["roc_auc", "cost"])
def test_a_broken_figure_leaves_the_alias(steps, monkeypatch, figure):
    first = steps.pipeline(WEAK)
    assess = train.assess
    monkeypatch.setattr(train, "assess", lambda *a: assess(*a) | {figure: np.nan})
    second = steps.pipeline()
    assert second["outcome"] == "gate failed" and "not a usable number" in second["reason"]
    assert champion() == first["version"] == "1"


def test_a_champion_with_a_broken_score_stops_the_comparison(steps, monkeypatch):
    first = steps.pipeline(WEAK)
    opened = train.open_model

    def broken(uri, version=""):
        model = opened(uri, version)
        if version == "1":
            model.pipeline["model"].coef_[:] = np.nan
        return model

    monkeypatch.setattr(train, "open_model", broken)
    with pytest.raises(ValueError, match="not a finite number"):
        steps.pipeline()
    assert champion() == first["version"] == "1"


def test_an_answer_that_was_never_in_training_goes_to_review(workspace, monkeypatch):
    frame = synthetic_frame()
    frame.loc[frame["purpose"] == "education", "purpose"] = "business"
    frame.to_csv(workspace.parent / "credit.csv", index=False)
    train.run(workspace, promote=True)
    monkeypatch.setattr(serve, "store", serve.ModelStore(f"models:/{NAME}@champion", 60))
    api = TestClient(serve.app)
    safe = serve.EXAMPLE | {"duration": 4, "status": ">= 200 DM or salary for at least 1 year"}
    known = api.post("/predict", json=safe | {"purpose": "business"}).json()
    assert known["decision"] == "approve" and known["unsupported_answers"] == []
    unseen = api.post("/predict", json=safe | {"purpose": "education"}).json()
    assert unseen["default_probability"] < unseen["threshold"]  # the score alone would approve
    assert unseen["decision"] == "review" and unseen["unsupported_answers"] == ["purpose"]
    assert api.post("/predict", json=safe | {"purpose": "banana"}).status_code == 422  # invalid, not unseen
