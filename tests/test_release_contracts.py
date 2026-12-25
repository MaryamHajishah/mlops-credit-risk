"""Independent regression probes for MaryamHajishah/mlops-credit-risk at ebd5a13.

From the project root, run this file with the locked training + dev environment.
Example command if this file is next to the repository directory
    uv run --locked --all-extras python -m pytest -q ../test_release_contracts.py

These tests assert the required behavior. Run in a fresh test process. They
include an isolated MLflow replay, CLI checks with simulated HTTP replies and
small unit probes. All inputs are synthetic. Preserve the behavior checked
when adapting internal imports, fixtures or output parsers after a refactor.

Added to the suite as they were written, with one change. test_nondefault_cost_is_not_called_one_sixth
used to call policies(cfg, split, features, penalty), which fitted a model inside the report. It is now
policies(outcomes, scores, threshold, costs), so the test passes the same scores directly.
"""

import json
import os
import runpy
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from credit_risk import audit, data, evaluate, export, serve, train
from credit_risk.config import load_config

ROOT = Path.cwd()
SCRIPTS = ROOT / "scripts"


@pytest.fixture
def cfg():
    return load_config(ROOT / "params.yaml")


@pytest.mark.parametrize("field", ["duration", "amount"])
def test_a_boolean_is_not_a_measurement(field):
    with pytest.raises(ValidationError):
        serve.Applicant.model_validate(serve.EXAMPLE | {field: True})


@pytest.fixture
def predict(monkeypatch):
    client = TestClient(serve.app, raise_server_exceptions=False)
    monkeypatch.setattr(serve, "record", lambda *args, **kwargs: None)

    def send(score, threshold=1 / 6):
        pipeline = SimpleNamespace(predict_proba=lambda x: np.tile([1 - score, score], (len(x), 1)))
        model = serve.LoadedModel("1", "demo", pipeline, threshold, list(serve.EXAMPLE), {}, {})
        monkeypatch.setattr(serve, "get_model", lambda: model)
        return client.post("/predict", json=serve.EXAMPLE)

    return send


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_bad_probability_never_produces_an_action(predict, value):
    response = predict(value)
    assert response.status_code == 500, response.text
    assert "decision" not in response.json()


@pytest.mark.parametrize("value", [0.1666587640848505, 1 / 6, 0.16668])
def test_decision_is_replayable_from_json(predict, value):
    response = predict(value)
    assert response.status_code == 200, response.text
    body = response.json()
    # If retaining legacy rounded fields, document and test the new full-precision pair.
    score = body.get("decision_score", body["default_probability"])
    cutoff = body.get("decision_threshold", body["threshold"])
    expected = "review" if value >= 1 / 6 else "approve"
    assert body["decision"] == expected
    assert (score >= cutoff) == (expected == "review"), body


@pytest.mark.parametrize("key", ["roc_auc", "brier_skill", "cost", "trivial_cost", "saving_confidence"])
def test_nan_blocks_the_gate(cfg, key):
    valid = dict(roc_auc=0.8, brier_skill=0.2, cost=0.5, trivial_cost=0.7, saving_confidence=0.95)
    assert evaluate.failed_gates(valid, cfg.gates) == []
    try:
        problems = evaluate.failed_gates(valid | {key: float("nan")}, cfg.gates)
    except ValueError:
        return
    assert problems, f"Gate silently accepted NaN for {key}"


def test_selection_rejects_penalty_outside_the_grid(cfg, tmp_path):
    choice = {
        "dataset_sha256": cfg.data.sha256,
        "settings": cfg.selection_settings(),
        "chosen": "logistic_regression",
        "penalty": 0.17,
        "candidates": [{"candidate": "logistic_regression", "chosen": True}],
        "penalties": [{"penalty": 0.3, "chosen": True}],
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(choice))
    with pytest.raises(ValueError):
        train.chosen_model(path, cfg, cfg.data.sha256)


def test_failed_download_preserves_the_prior_export(tmp_path, monkeypatch):
    dst = tmp_path / "model"
    dst.mkdir()
    before = {
        "release.json": b'{"name":"credit-risk-sgc","version":"1","run_id":"old"}',
        "sentinel": b"previous bytes",
    }
    for name, content in before.items():
        (dst / name).write_bytes(content)
    registry = MagicMock()
    registry.get_model_version_by_alias.return_value = SimpleNamespace(version="2", run_id="new")
    monkeypatch.setattr(export, "MlflowClient", lambda: registry)

    def fail(**kwargs):
        raise OSError("simulated download failure")

    monkeypatch.setattr(export.mlflow.artifacts, "download_artifacts", fail)
    with pytest.raises(OSError, match="simulated download failure"):
        export.export(dst=dst)
    assert {p.name: p.read_bytes() for p in dst.iterdir()} == before


def test_nondefault_cost_is_not_called_one_sixth(cfg):
    cfg.costs.false_approve = 3
    assert cfg.costs.threshold == 0.25
    table = audit.policies(pd.Series([0, 1]), np.array([0.2, 0.3]), cfg.costs.threshold, cfg.costs)
    assert not any("1/6" in label for label in table.index), table


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("| 0.670 |", "| 1 |"),
        ("| 0.62 |", "| 1 |"),
        ("| ROC AUC | Brier skill | Cost |", "| Cost | Brier skill | ROC AUC |"),
    ],
)
def test_a_report_cannot_change_precision_or_swap_headers(monkeypatch, old, new):
    # Reuse the repository's own matching report, then change a single part.
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
    fixture = runpy.run_path(str(ROOT / "tests/test_documents.py"))
    problems = fixture["check_results"].problems
    text, choice, runs = fixture["RESULTS"], fixture["CHOICE"], [fixture["RUN"]]
    assert text.count(old) == 1
    assert not problems(text, choice, runs)
    try:
        errors = problems(text.replace(old, new), choice, runs)
    except ValueError:
        return
    assert errors, f"Checker accepted {old!r} changed to {new!r}"


def run_cli(monkeypatch, filename, *args):
    script = str(SCRIPTS / filename)
    monkeypatch.setattr(sys, "argv", [script, *args])
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    return 0


@pytest.mark.parametrize("case", ["valid", "missing", "inverted"])
def test_smoke_checks_the_action(monkeypatch, case):
    prediction = {
        "request_id": "c85fc560-e1f2-4c64-b3b7-c818b41c77d1",
        "default_probability": 0.08,
        "threshold": 1 / 6,
        "model_version": "1",
        "decision": "approve",
        "reasons": [],
    }
    if case == "missing":
        prediction = {"default_probability": 0.08, "reasons": []}
    elif case == "inverted":
        prediction["decision"] = "review"

    def fake_open(request, **kwargs):
        reply = MagicMock()
        status, content = 200, json.dumps({"status": "ready", "model_version": "1"})
        if request.selector == "/predict":
            data = json.loads(request.data)
            if len(request.data) > 16384:
                status, content = 413, "{}"
            elif data["purpose"] == "banana" or data["duration"] == 0 or "age" in data:
                status, content = 422, "{}"
            else:
                content = json.dumps(prediction)
        elif request.selector == "/metrics":
            content = 'credit_risk_predictions_total{decision="approve",model_version="1"} 1'
        reply.__enter__.return_value = reply
        reply.status = status
        reply.read.return_value = content.encode()
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    status = run_cli(monkeypatch, "smoke.py", "http://example.invalid")
    assert (status == 0) == (case == "valid")


@pytest.mark.parametrize("status", [200, 500])
def test_traffic_command_reports_failure(monkeypatch, status):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import smoke

    monkeypatch.setattr(data, "load", lambda path: pd.DataFrame([serve.EXAMPLE] * 4))
    monkeypatch.setattr(smoke, "wait_until_ready", lambda url: None)
    monkeypatch.setattr(smoke, "call", lambda *args: (status, "{}"))
    result = run_cli(monkeypatch, "traffic.py", "http://example.invalid", "--rows", "4")
    assert (result == 0) == (status == 200)


def test_audit_reports_the_exported_winner_after_rejection(tmp_path, monkeypatch, capsys):
    """Use a real isolated MLflow registry and the project's synthetic data.

    First train with the signal. Then remove both informative features to force
    a rejection. Keep the same rows, costs and split throughout. The test
    checks the existing text interface. After refactoring, also compare
    structured winner IDs and all per-row actions to the exported artifact.
    """
    import re

    import mlflow
    import yaml

    from credit_risk import registry, select

    synthetic_frame = runpy.run_path(str(ROOT / "tests/conftest.py"))["synthetic_frame"]
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'sandbox.db'}"
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    for key in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(key, raising=False)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    try:
        synthetic_frame().to_csv("credit.csv", index=False)
        params = yaml.safe_load((ROOT / "params.yaml").read_text())
        params["data"].update(path="credit.csv", sha256=data.fingerprint(data.load("credit.csv")))
        params["selection"].update(candidates=["logistic_regression"], folds=3, repeats=2)
        params["fairness"]["penalties"] = [0, 0.3]
        selection = Path("dist/selection.json")
        for stage in ("winner", "weaker"):
            if stage == "weaker":
                params["features"]["exclude"].extend(["status", "duration"])
            Path("params.yaml").write_text(yaml.safe_dump(params))
            select.run(out=selection)
            result = train.run(selection=selection)
            with Path("dist/runs.jsonl").open("w") as stream:
                stream.write(json.dumps(result) + "\n")
            if stage == "winner":
                assert result["promoted"], result["reason"]
                winner = result["run_id"]
            else:
                assert not result["promoted"], result["reason"]
                assert result["run_id"] != winner

        release = export.export()
        assert release["run_id"] == winner
        cfg = load_config()
        (_, held, _, labels), *_ = train.load_split(cfg)
        artifact = str(Path("dist/model").resolve())
        meta = registry.model_metadata(artifact)
        scores = registry.load_pipeline(artifact).predict_proba(held[meta["features"]])[:, 1]
        cost = evaluate.cost_per_row(labels, scores, meta["threshold"], cfg.costs).mean()
        assert not np.isclose(cost, result["cost"]), "Fixture needs two distinguishable models"
        monkeypatch.setattr(audit, "SPLITS", 2)
        monkeypatch.setattr(audit, "RESAMPLES", 50)
        capsys.readouterr()
        audit.run(images=tmp_path / "plots")
        output = capsys.readouterr().out
        row = re.search(r"^released model at 1/6\s+([0-9.]+)", output, re.MULTILINE)
        assert row, "Adapt this reader to the new winner table if the audit format changed"
        assert float(row[1]) == pytest.approx(cost, abs=0.00051), (
            f"Export cost {cost:.3f}. Audit reports {row[1]}. Rejected candidate cost {result['cost']:.3f}."
        )
    finally:
        mlflow.set_tracking_uri(old_tracking)
        mlflow.set_registry_uri(old_registry)
