import asyncio
import json
import stat

import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

import credit_risk.serve as serve
from credit_risk.export import export
from credit_risk.schema import PROTECTED
from credit_risk.train import run

NAME = "credit-risk-sgc"
RISKY = serve.EXAMPLE | {"duration": 72, "status": "< 0 DM"}
SAFE = serve.EXAMPLE | {"duration": 4, "status": ">= 200 DM or salary for at least 1 year"}


@pytest.fixture
def api(workspace, monkeypatch):
    """The app with a fresh model store. refresh_seconds=0 checks the alias on every request."""
    serve.recent_scores.clear()
    monkeypatch.setattr(serve, "store", serve.ModelStore("models:/credit-risk-sgc@champion", 0))
    return TestClient(serve.app)


def test_predict(api, workspace):
    run(workspace)
    risky, safe = (api.post("/predict", json=body).json() for body in (RISKY, SAFE))
    assert risky["default_probability"] > 0.8 and risky["decision"] == "review"
    assert safe["default_probability"] < 0.1 and safe["decision"] == "approve"
    assert risky["model_version"] == "1" and risky["threshold"] == pytest.approx(1 / 6, abs=1e-4)
    assert risky["request_id"] != safe["request_id"]


def test_each_decision_comes_with_its_reasons(api, workspace):
    run(workspace)
    risky, safe = (api.post("/predict", json=body).json() for body in (RISKY, SAFE))
    names = [r["feature"] for r in risky["reasons"]]
    assert 1 <= len(names) <= 3 and names[0] in {"duration", "status"}
    assert all(set(r) == {"feature", "value", "effect"} for r in risky["reasons"])
    assert not set(names) & set(PROTECTED)  # a protected attribute can never be a reason
    effects = [r["effect"] for r in risky["reasons"]]
    assert effects == sorted(effects, reverse=True) and all(e > 0 for e in effects)
    assert safe["reasons"] == [] or safe["reasons"][0]["effect"] < risky["reasons"][0]["effect"]


def test_a_model_without_the_stored_distributions_still_serves(api, workspace, monkeypatch):
    run(workspace)
    meta = serve.model_metadata(f"models:/{NAME}/1")
    assert meta.pop("distributions")
    monkeypatch.setattr(serve, "model_metadata", lambda _: meta)
    body = api.post("/predict", json=RISKY).json()
    assert body["decision"] == "review" and body["reasons"] == []


def test_the_decision_uses_the_threshold_stored_with_the_model(api, workspace, edit):
    edit("costs", {"false_approve": 1, "false_review": 9})  # threshold 0.9
    edit("gates", {"min_roc_auc": 0.5, "min_brier_skill": 0.0})
    run(workspace)
    body = api.post("/predict", json=serve.EXAMPLE | {"duration": 40, "status": "< 0 DM"}).json()
    assert body["threshold"] == 0.9
    assert (body["decision"] == "review") == (body["default_probability"] >= 0.9)


@pytest.mark.parametrize(
    "change",
    [
        {"purpose": "banana"},  # unknown category
        {"duration": 0},  # out of range
        {"amount": 1_000_000},
        {"installment_rate": 4},  # a source code, not its label
        {"checking_status": "<0"},  # a field of the earlier data
        {"age": 30},  # protected attribute, not accepted
        {"personal_status_sex": "female: non-single or male: single"},
        {"housing": None},
    ],
)
def test_invalid_input_is_rejected(api, change):
    assert api.post("/predict", json=serve.EXAMPLE | change).status_code == 422


def test_the_error_names_the_field_but_does_not_echo_the_value(api):
    response = api.post("/predict", json=serve.EXAMPLE | {"purpose": "banana"})
    assert response.json()["detail"][0]["field"] == "purpose" and "'banana'" not in response.text


def test_missing_field_and_infinity_are_rejected(api):
    body = {k: v for k, v in serve.EXAMPLE.items() if k != "duration"}
    assert api.post("/predict", json=body).status_code == 422
    raw = json.dumps(serve.EXAMPLE | {"amount": float("inf")})
    response = api.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422


@pytest.mark.parametrize("chunked", [False, True])
def test_an_oversized_body_is_refused(api, chunked):
    """With and without a Content-Length header. The limit itself still reaches the validation."""
    body = json.dumps(serve.EXAMPLE).encode()

    def post(size):
        content = body.ljust(size)  # spaces after the JSON are valid
        parts = (content[i : i + 1000] for i in range(0, size, 1000))
        headers = {"content-type": "application/json"}
        return api.post("/predict", content=parts if chunked else content, headers=headers)

    assert post(serve.MAX_BODY).status_code == 503  # accepted, and there is no model in this test
    refused = post(serve.MAX_BODY + 1)
    assert refused.status_code == 413 and "over 16384 bytes" in refused.json()["detail"]


def test_an_endless_body_is_not_read_to_the_end(api):
    sent = []

    def endless():
        for _ in range(1000):
            sent.append(1)
            yield b" " * 1000

    async def receive():
        return {"type": "http.request", "body": next(stream), "more_body": True}

    async def send(message):
        answers.append(message)

    stream, answers = endless(), []
    scope = {"type": "http", "method": "POST", "path": "/predict", "headers": []}
    asyncio.run(serve.BodyLimit(None)(scope, receive, send))
    assert answers[0]["status"] == 413 and len(sent) == 17


def test_without_a_model_the_process_is_alive_but_not_ready(api):
    assert api.get("/health").status_code == 200
    assert api.get("/ready").status_code == 503
    response = api.post("/predict", json=serve.EXAMPLE)
    assert response.status_code == 503 and response.json() == {"detail": "model not available"}


def test_a_new_champion_is_served_without_a_restart(api, workspace, edit):
    edit("features.exclude", [*PROTECTED, "status"])
    edit("gates.min_brier_skill", 0.0)
    run(workspace)
    assert api.get("/ready").json()["model_version"] == "1"
    edit("features.exclude", list(PROTECTED))
    assert run(workspace)["promoted"]
    assert api.post("/predict", json=SAFE).json()["model_version"] == "2"


def test_the_current_model_keeps_serving_when_the_registry_is_down(api, workspace, monkeypatch):
    run(workspace)
    assert api.get("/ready").json()["model_version"] == "1"

    def broken(*_, **__):
        raise MlflowException("registry is down")

    monkeypatch.setattr(serve.MlflowClient, "get_model_version_by_alias", broken)
    before = serve.REFRESH_ERRORS._value.get()
    assert api.post("/predict", json=SAFE).status_code == 200
    assert serve.REFRESH_ERRORS._value.get() == before + 1


def test_a_model_that_needs_protected_attributes_is_not_served(api, workspace, monkeypatch):
    run(workspace)
    monkeypatch.setattr(serve, "model_metadata", lambda _: {"features": ["duration", "age"]})
    assert api.get("/ready").status_code == 503


def test_a_pickled_model_is_not_served(api, workspace, monkeypatch):
    run(workspace)
    monkeypatch.setattr(serve, "flavor", lambda _: {"serialization_format": "cloudpickle"})
    assert api.get("/ready").status_code == 503


def test_a_full_disk_does_not_stop_predictions(api, workspace, tmp_path, monkeypatch):
    run(workspace)
    monkeypatch.setattr(serve, "PREDICTION_LOG", str(tmp_path / "missing" / "predictions.jsonl"))
    before = serve.LOG_ERRORS._value.get()
    assert api.post("/predict", json=SAFE).status_code == 200
    assert serve.LOG_ERRORS._value.get() == before + 1


def test_an_exported_model_is_served_without_a_registry(workspace, tmp_path, monkeypatch):
    run(workspace)
    export(dst=tmp_path / "model")
    mlflow.set_tracking_uri("sqlite:////nonexistent/mlflow.db")  # any call to a store fails
    monkeypatch.setattr(serve, "store", serve.ModelStore(str(tmp_path / "model"), 0))
    assert TestClient(serve.app).post("/predict", json=SAFE).json()["model_version"] == "1"


def test_metrics_and_prediction_log(api, workspace, tmp_path, monkeypatch):
    run(workspace)
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(serve, "PREDICTION_LOG", str(log))
    for _ in range(serve.MIN_ROWS):
        api.post("/predict", json=RISKY)
    text = api.get("/metrics").text
    assert 'credit_risk_predictions_total{decision="review",model_version="1"}' in text
    assert 'credit_risk_model_info{model_version="1"} 1.0' in text
    assert serve.SCORE_PSI._value.get() > 0.25  # every applicant is risky, which is drift
    lines = log.read_text().splitlines()
    assert len(lines) == serve.MIN_ROWS
    record = json.loads(lines[0])
    assert record["features"]["duration"] == 72 and record["model_version"] == "1"
    assert record["model_run_id"] == serve.model_run_id(f"models:/{NAME}@champion") is not None


def test_only_the_owner_can_read_a_new_prediction_log(api, workspace, tmp_path, monkeypatch):
    run(workspace)
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setattr(serve, "PREDICTION_LOG", str(log))
    assert api.post("/predict", json=SAFE).status_code == 200
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
