"""HTTP API for the champion model."""

import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from mlflow.tracking import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, create_model

from .explain import reasons
from .monitor import MIN_ROWS, WINDOW, column_psi
from .registry import StoredModel as LoadedModel
from .registry import champion_uri, open_model
from .schema import CATEGORICAL, FEATURES, NUMERIC, WHOLE
from .scores import InvalidScore

log = logging.getLogger("credit_risk.serve")

MODEL_URI = os.getenv("MODEL_URI")  # without it, the champion that params.yaml names
REFRESH_SECONDS = float(os.getenv("MODEL_REFRESH_SECONDS", "60"))
PREDICTION_LOG = os.getenv("PREDICTION_LOG")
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
INVALID_SCORES = Counter("credit_risk_invalid_scores_total", "Requests without a decision: no usable score")
SCORE_PSI.set(float("nan"))  # unknown until there are enough scores

recent_scores: deque[float] = deque(maxlen=WINDOW)
_record_lock = threading.Lock()


def _number(column: str) -> tuple:
    """strict: true, "12" and null are not measurements, and Python would read true as 1."""
    low, high = NUMERIC[column]
    whole = {"multiple_of": 1} if column in WHOLE else {}
    return (float, Field(strict=True, ge=low, le=high, allow_inf_nan=False, **whole))


# A made-up applicant, not a row from the data. The README and scripts/smoke.py send the same file.
EXAMPLE = json.loads(Path(__file__).with_name("example.json").read_text())

# Built from the data contract. extra="forbid" also refuses the protected attributes.
Applicant = create_model(
    "Applicant",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]}),
    **{c: _number(c) for c in NUMERIC if c in FEATURES},
    **{c: (Literal[tuple(CATEGORICAL[c])], ...) for c in CATEGORICAL if c in FEATURES},
)


class Reason(BaseModel):
    """A risk-raising factor in this model. It is not a cause."""

    feature: str
    value: float | str
    effect: float = Field(description="How much this answer raises the default probability, alone")


class Prediction(BaseModel):
    """The decision can be repeated from the response: `review` if default_probability >= threshold or if
    unsupported_answers is not empty, and `approve` otherwise. Neither number is rounded."""

    request_id: str
    default_probability: float
    decision: Literal["approve", "review"]
    threshold: float
    model_version: str
    model_run_id: str | None = Field(description="The training run of the model. A version is not unique")
    unsupported_answers: list[str] = Field(
        description="Valid answers that the model never saw in training. One is enough for `review`"
    )
    reasons: list[Reason] = Field(
        description="Up to 3 answers that raise the risk most above that of the average applicant"
    )


class ModelStore:
    """Holds the served model and swaps it when the champion alias moves."""

    def __init__(self, uri: str | None, refresh_seconds: float):
        self.uri, self.refresh_seconds = uri, refresh_seconds
        self._model: LoadedModel | None = None
        self._next_check = 0.0
        self._lock = threading.Lock()

    def _current(self) -> tuple[str, str]:
        """(version, uri to load) the store should be serving now."""
        uri = self.uri or champion_uri()
        alias = re.fullmatch(r"models:/([^/@]+)@(.+)", uri)
        if alias:
            name = alias[1]
            version = str(MlflowClient().get_model_version_by_alias(name, alias[2]).version)
            return version, f"models:/{name}/{version}"
        release = Path(uri) / "release.json"  # a model baked into the image
        return (json.loads(release.read_text())["version"] if release.exists() else "local"), uri

    def _refresh(self) -> None:
        version, uri = self._current()
        if self._model is None or version != self._model.version:
            model = open_model(uri, version)
            model.decide(pd.DataFrame([Applicant(**EXAMPLE).model_dump()]))  # raises, and the old model stays
            self._model = replace(model, loaded_at=datetime.now(UTC).isoformat())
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

    def is_current(self, model: LoadedModel) -> bool:
        """False for a request that started before the model was replaced and ends after it."""
        return self._model is None or self._model.loaded_at == model.loaded_at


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


app = FastAPI(title="credit-risk", version="2.0.0", lifespan=lifespan)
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
    model = get_model()
    return {"status": "ready", "model_version": model.version, "model_run_id": model.run_id}


@app.get("/metrics", include_in_schema=False)
def prometheus():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(applicant: Applicant) -> Prediction:
    model, answers = get_model(), applicant.model_dump()
    try:
        with LATENCY.time():
            frame = pd.DataFrame([answers])[model.features]
            (decided,) = model.decide(frame).itertuples()
            why = reasons(model.pipeline, frame, model.distributions) if model.distributions else []
    except InvalidScore as exc:
        INVALID_SCORES.inc()
        log.error("model v%s: %s, so there is no decision", model.version, exc)
        raise HTTPException(500, "no valid score, so no decision") from exc
    prediction = Prediction(
        request_id=str(uuid.uuid4()),
        default_probability=float(decided.score),
        decision="review" if decided.review else "approve",
        threshold=model.threshold,
        model_version=model.version,
        model_run_id=model.run_id,
        unsupported_answers=decided.unsupported,
        reasons=why,
    )
    record(prediction, answers, model)
    return prediction


def record(prediction: Prediction, features: dict, model: LoadedModel) -> None:
    """Metrics for Prometheus, and one JSON line per prediction for the drift report."""
    PREDICTIONS.labels(prediction.decision, prediction.model_version).inc()
    SCORES.observe(prediction.default_probability)
    with _record_lock:  # requests run in threads
        if store.is_current(model):  # a late request of the replaced model has another distribution
            recent_scores.append(prediction.default_probability)
        window = list(recent_scores)
        if PREDICTION_LOG:
            line = {"time": datetime.now(UTC).isoformat(), **prediction.model_dump()}
            line |= {"model_loaded_at": model.loaded_at, "features": features}
            try:
                # The answers are personal data, so only the owner may read a new log file.
                with open(PREDICTION_LOG, "a", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
                    f.write(json.dumps(line) + "\n")
            except OSError:  # a full disk must not stop decisions, but it must be visible
                LOG_ERRORS.inc()
                log.exception("prediction %s was not logged", prediction.request_id)
    if len(window) >= MIN_ROWS and "score" in model.reference:
        SCORE_PSI.set(column_psi(model.reference["score"], window))
