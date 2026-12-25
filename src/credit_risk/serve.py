"""HTTP API for the champion model."""

import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from mlflow.models import Model
from mlflow.tracking import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, create_model

from .explain import reasons
from .monitor import MIN_ROWS, column_psi
from .registry import LEGACY_THRESHOLD, load_pipeline, model_metadata, model_run_id
from .schema import CATEGORICAL, FEATURES, NUMERIC

log = logging.getLogger("credit_risk.serve")

MODEL_URI = os.getenv("MODEL_URI", "models:/credit-risk-sgc@champion")
REFRESH_SECONDS = float(os.getenv("MODEL_REFRESH_SECONDS", "60"))
PREDICTION_LOG = os.getenv("PREDICTION_LOG")
WINDOW = 1000  # latest scores used for the live drift gauge
MAX_BODY = 16 * 1024  # bytes. A full request has about 700

PREDICTIONS = Counter("credit_risk_predictions_total", "Predictions served", ["decision", "model_version"])
LATENCY = Histogram("credit_risk_predict_seconds", "Time to score one applicant")
SCORES = Histogram(
    "credit_risk_score", "Predicted default probability", buckets=[i / 10 for i in range(1, 11)]
)
SCORE_PSI = Gauge("credit_risk_score_psi", f"PSI of the last {WINDOW} scores against training")
MODEL_INFO = Gauge("credit_risk_model_info", "1 for the model version being served", ["model_version"])
REFRESH_ERRORS = Counter("credit_risk_model_refresh_errors_total", "Failed checks for a new champion")
LOG_ERRORS = Counter("credit_risk_prediction_log_errors_total", "Predictions that could not be logged")
INVALID_SCORES = Counter("credit_risk_invalid_scores_total", "Requests without a decision: score not finite")
SCORE_PSI.set(float("nan"))  # unknown until there are enough scores

recent_scores: deque[float] = deque(maxlen=WINDOW)
_record_lock = threading.Lock()


def _number(bounds: tuple[float, float]) -> tuple:
    return (float, Field(ge=bounds[0], le=bounds[1], allow_inf_nan=False))


# A made-up applicant, not a row from the data.
EXAMPLE = {
    "duration": 12,
    "amount": 1500,
    "status": "< 0 DM",
    "credit_history": "all credits at this bank paid back duly",
    "purpose": "furniture/equipment",
    "savings": "100 <= x < 500 DM",
    "employment_duration": ">= 7 yrs",
    "installment_rate": "25 <= x < 35",
    "other_debtors": "none",
    "present_residence": ">= 7 yrs",
    "property": "car or other",
    "other_installment_plans": "none",
    "housing": "rent",
    "number_credits": "2-3",
    "job": "skilled employee/official",
    "people_liable": "0 to 2",
    "telephone": "yes (under customer name)",
}

# Built from the data contract. extra="forbid" also refuses the protected attributes.
Applicant = create_model(
    "Applicant",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]}),
    **{c: _number(NUMERIC[c]) for c in NUMERIC if c in FEATURES},
    **{c: (Literal[tuple(CATEGORICAL[c])], ...) for c in CATEGORICAL if c in FEATURES},
)


class Reason(BaseModel):
    feature: str
    value: float | str
    effect: float = Field(description="How much this answer raises the default probability")


class Prediction(BaseModel):
    request_id: str
    default_probability: float
    decision: Literal["approve", "review"]
    threshold: float
    model_version: str
    reasons: list[Reason] = Field(
        description="Up to 3 answers that raise the risk most above that of the average applicant"
    )


@dataclass(frozen=True)
class LoadedModel:
    version: str
    run_id: str | None
    pipeline: Any
    threshold: float
    features: list[str]
    reference: dict
    distributions: dict  # empty for models trained before they were stored: such a model gives no reasons


class InvalidScore(ValueError):
    """The model gave nan or an infinite number instead of a probability."""


def score(model: LoadedModel, answers: dict) -> tuple[pd.DataFrame, float]:
    """The model's inputs and the default probability. Every comparison with nan is false, so without this
    check a nan would be below the threshold and become an approval."""
    frame = pd.DataFrame([answers])[model.features]
    probability = float(model.pipeline.predict_proba(frame)[0, 1])
    if not math.isfinite(probability):
        raise InvalidScore(f"model v{model.version} gave a score that is not a finite number")
    return frame, probability


def flavor(uri: str) -> dict:
    return Model.load(uri).flavors.get("sklearn", {})


def load_model(uri: str, version: str) -> LoadedModel:
    meta = model_metadata(uri)
    features = meta.get("features")
    if not features or not set(features) <= set(FEATURES):
        raise ValueError(f"model v{version} needs inputs this API does not collect")
    if flavor(uri).get("serialization_format") != "skops":
        raise ValueError(f"model v{version} is a pickle, which can run code when it is loaded")
    model = LoadedModel(
        version=version,
        run_id=model_run_id(uri),
        pipeline=load_pipeline(uri),
        threshold=meta.get("threshold", LEGACY_THRESHOLD),
        features=features,
        reference=meta.get("reference", {}),
        distributions=meta.get("distributions", {}),
    )
    score(model, Applicant(**EXAMPLE).model_dump())  # a model that fails here is never taken into service
    return model


class ModelStore:
    """Holds the served model and swaps it when the champion alias moves."""

    def __init__(self, uri: str, refresh_seconds: float):
        self.uri, self.refresh_seconds = uri, refresh_seconds
        self._model: LoadedModel | None = None
        self._next_check = 0.0
        self._lock = threading.Lock()

    def _current(self) -> tuple[str, str]:
        """(version, uri to load) the store should be serving now."""
        alias = re.fullmatch(r"models:/([^/@]+)@(.+)", self.uri)
        if alias:
            name = alias[1]
            version = str(MlflowClient().get_model_version_by_alias(name, alias[2]).version)
            return version, f"models:/{name}/{version}"
        release = Path(self.uri) / "release.json"  # a model baked into the image
        return (json.loads(release.read_text())["version"] if release.exists() else "local"), self.uri

    def _refresh(self) -> None:
        version, uri = self._current()
        if self._model is None or version != self._model.version:
            self._model = load_model(uri, version)
            MODEL_INFO.clear()
            MODEL_INFO.labels(version).set(1)
            recent_scores.clear()  # scores of two models are not one distribution
            SCORE_PSI.set(float("nan"))
            log.info("serving model version %s", version)

    def get(self) -> LoadedModel:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._refresh()
                    self._next_check = time.monotonic() + self.refresh_seconds
        elif time.monotonic() >= self._next_check and self._lock.acquire(blocking=False):
            try:
                self._next_check = time.monotonic() + self.refresh_seconds
                self._refresh()
            except Exception:
                REFRESH_ERRORS.inc()
                log.exception("champion check failed, still serving version %s", self._model.version)
            finally:
                self._lock.release()
        return self._model


store = ModelStore(MODEL_URI, REFRESH_SECONDS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        store.get()  # load before the first request, but start anyway so /ready can report the problem
    except Exception:
        log.exception("no model at start-up")
    yield


class BodyLimit:
    """Refuse a request body over MAX_BODY with a 413. The bytes are counted as they arrive, because a
    client can leave out the Content-Length header or lie in it."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return None
            body, more = body + message.get("body", b""), message.get("more_body", False)
            if len(body) > MAX_BODY:
                refusal = JSONResponse({"detail": f"the request body is over {MAX_BODY} bytes"}, 413)
                return await refusal(scope, receive, send)
        whole = [{"type": "http.request", "body": body, "more_body": False}]

        async def replay():
            return whole.pop() if whole else await receive()

        return await self.app(scope, replay, send)


app = FastAPI(title="credit-risk", version="1.0.0", lifespan=lifespan)
app.add_middleware(BodyLimit)


@app.exception_handler(RequestValidationError)
async def invalid_request(_, exc: RequestValidationError):
    """Name the field and the problem without echoing the value: it is personal data, and an infinite
    number is not even valid JSON, which would turn this 422 into a 500."""
    detail = [{"field": ".".join(map(str, e["loc"][1:])), "problem": e["msg"]} for e in exc.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


def get_model() -> LoadedModel:
    try:
        return store.get()
    except Exception as exc:
        log.exception("model not available")
        raise HTTPException(503, "model not available") from exc


@app.get("/", include_in_schema=False)
async def start():
    """A person who opens the printed address gets the description of the API and not a 404."""
    return RedirectResponse("/docs")


@app.get("/health")
async def health():
    """Liveness: the process answers."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness: a model is loaded and can score."""
    return {"status": "ready", "model_version": get_model().version}


@app.get("/metrics", include_in_schema=False)
def prometheus():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(applicant: Applicant) -> Prediction:
    model = get_model()
    try:
        with LATENCY.time():
            frame, probability = score(model, applicant.model_dump())
            why = reasons(model.pipeline, frame, model.distributions) if model.distributions else []
    except InvalidScore as exc:
        INVALID_SCORES.inc()
        log.error("%s, so there is no decision", exc)
        raise HTTPException(500, "no valid score, so no decision") from exc
    prediction = Prediction(
        request_id=str(uuid.uuid4()),
        default_probability=round(probability, 4),
        decision="review" if probability >= model.threshold else "approve",
        threshold=round(model.threshold, 4),
        model_version=model.version,
        reasons=why,
    )
    record(prediction, applicant.model_dump(), probability, model)
    return prediction


def record(prediction: Prediction, features: dict, probability: float, model: LoadedModel) -> None:
    """Metrics for Prometheus, and one JSON line per prediction for the drift report."""
    PREDICTIONS.labels(prediction.decision, prediction.model_version).inc()
    SCORES.observe(probability)
    with _record_lock:  # requests run in threads
        recent_scores.append(probability)
        window = list(recent_scores)
        if PREDICTION_LOG:
            line = {"time": datetime.now(UTC).isoformat(), **prediction.model_dump()}
            line |= {"model_run_id": model.run_id, "features": features}
            try:
                # The answers are personal data, so only the owner may read a new log file.
                with open(PREDICTION_LOG, "a", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
                    f.write(json.dumps(line) + "\n")
            except OSError:  # a full disk must not stop decisions, but it must be visible
                LOG_ERRORS.inc()
                log.exception("prediction %s was not logged", prediction.request_id)
    if len(window) >= MIN_ROWS and "score" in model.reference:
        SCORE_PSI.set(column_psi(model.reference["score"], window))
