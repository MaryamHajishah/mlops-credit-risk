"""The stored model: how it is opened, what it decides, and when it becomes the champion."""

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import skops.io
from mlflow.models import Model
from mlflow.tracking import MlflowClient

from .config import Costs, Promotion, load_config
from .evaluate import action_cost, assess, paired_bootstrap
from .schema import FEATURES
from .scores import positive_scores

# skops refuses types it does not know. Gradient boosting needs scikit-learn's tree storage.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]
# Written beside a model by the export and by MLflow's registry. They say where a copy came from.
NOT_THE_MODEL = {"release.json", "registered_model_meta"}


@dataclass(frozen=True)
class StoredModel:
    """One model as it was saved, with its own inputs and its own threshold.

    Promotion, the export, the release report, the drift report and the API open a model with open_model()
    and decide with decide(). None of them fits a model or takes a threshold from the settings, so they
    cannot disagree about what the released model does.
    """

    version: str
    run_id: str | None
    pipeline: Any
    threshold: float
    features: list[str]
    reference: dict
    distributions: dict  # empty for models trained before they were stored: such a model gives no reasons
    recipe: dict = field(default_factory=dict)  # empty for models trained before 2.0.0
    development: dict = field(default_factory=dict)  # out-of-fold figures of that recipe, or empty
    sha256: str = ""
    loaded_at: str = ""

    def unsupported(self, X: pd.DataFrame) -> list[list[str]]:
        """For each row, the answers that are allowed and that this model never saw in training."""
        known = {c: d["values"] for c, d in self.distributions.items() if isinstance(d["values"][0], str)}
        unseen = {c: ~X[c].isin(values).to_numpy() for c, values in known.items() if c in X}
        return [[c for c, rows in unseen.items() if rows[i]] for i in range(len(X))]

    def decide(self, X: pd.DataFrame) -> pd.DataFrame:
        """Score, unsupported answers and action for each row. `review` is true at the threshold and above
        it, and for an applicant with an unsupported answer, whose score rests on less than it seems."""
        scores, unsupported = positive_scores(self.pipeline, X[self.features]), self.unsupported(X)
        review = (scores >= self.threshold) | np.array([bool(names) for names in unsupported], dtype=bool)
        return pd.DataFrame({"score": scores, "unsupported": unsupported, "review": review}, index=X.index)

    @property
    def identity(self) -> dict:
        return {"version": self.version, "run_id": self.run_id, "artifact_sha256": self.sha256}


def champion_uri(params: str | Path = "params.yaml") -> str:
    """Name and alias come from one place, for training, export, serving and monitoring alike."""
    cfg = load_config(params).promotion
    return f"models:/{cfg.registered_model}@{cfg.alias}"


def champion_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Version behind the alias, or None if there is none yet.

    A model that is not registered and an alias that is not set are values, not exceptions. Any real error
    (registry down, no permission) reaches the caller, so an outage can never look like an empty registry.
    """
    if not client.search_registered_models(f"name='{name}'"):
        return None
    version = client.get_registered_model(name).aliases.get(alias)
    return None if version is None else str(version)


def model_metadata(uri: str) -> dict:
    """Read from the model's own MLmodel file. get_model_info() would ask the tracking store as well,
    and the image has none."""
    return Model.load(uri).metadata or {}


def model_run_id(uri: str) -> str | None:
    """The run that trained the model. A version number does not identify it: every registry starts at 1."""
    return Model.load(uri).run_id


def model_format(uri: str) -> str | None:
    return Model.load(uri).flavors.get("sklearn", {}).get("serialization_format")


def model_sha256(folder: str | Path) -> str:
    """One hash for the files of a model, whatever folder or registry they were copied from."""
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        if name not in NOT_THE_MODEL:
            digest.update(f"{name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def load_pipeline(uri: str):
    """Load a skops model with the allow-list above. mlflow.sklearn.load_model() would trust the list
    written inside the model file, so a tampered file could allow anything."""
    folder = Path(uri) if Path(uri).is_dir() else Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    return skops.io.load(folder / "model.skops", trusted=TRUSTED_TYPES)


def open_model(uri: str, version: str = "") -> StoredModel:
    """Open a stored model, or raise if anything about it could turn into a wrong decision."""
    folder = str(uri) if Path(uri).is_dir() else mlflow.artifacts.download_artifacts(artifact_uri=str(uri))
    named = f"model v{version}" if version else "the model"
    if model_format(folder) != "skops":
        raise ValueError(f"{named} is a pickle, which can run code when it is loaded")
    pipeline, meta = load_pipeline(folder), model_metadata(folder)
    features, threshold = meta.get("features"), meta.get("threshold")
    if not features or not set(features) <= set(FEATURES):
        raise ValueError(f"{named} needs inputs this project does not collect")
    if not (isinstance(threshold, int | float) and math.isfinite(threshold) and 0 < threshold < 1):
        raise ValueError(f"{named} has no usable threshold: {threshold}")
    if list(pipeline.classes_) != [0, 1]:
        raise ValueError(
            f"{named} orders its classes as {list(pipeline.classes_)}, and bad must be the second"
        )
    return StoredModel(
        version=version,
        run_id=model_run_id(folder),
        pipeline=pipeline,
        threshold=float(threshold),
        features=features,
        reference=meta.get("reference", {}),
        distributions=meta.get("distributions", {}),
        recipe=meta.get("recipe", {}),
        development=meta.get("development", {}),
        sha256=model_sha256(folder),
    )


def recipe_sha256(recipe: dict) -> str:
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    outcome: str  # "first release", "promoted" or "refused"
    reason: str
    comparison: dict[str, float]


def promote_if_better(
    client: MlflowClient,
    cfg: Promotion,
    costs: Costs,
    challenger: StoredModel,
    champion: StoredModel | None,
    X,
    y,
) -> Decision:
    """Move the alias only if the challenger costs less than the champion on the same rows.

    Both are stored models and both are scored here. Comparing with a metric stored by an older run would
    be wrong as soon as the data, the split or the seed changes. If the split did change, the champion
    has already seen some of these rows, which favours it: the error is on the safe side.

    A model that gives a broken score stops the run, and the alias stays.
    """
    if champion is None:
        positive_scores(challenger.pipeline, X[challenger.features])
        client.set_registered_model_alias(cfg.registered_model, cfg.alias, challenger.version)
        return Decision("first release", "first model to pass the gates", {})

    old, new = (action_cost(y, m.decide(X)["review"], costs) for m in (champion, challenger))
    result = paired_bootstrap(old, new)
    promoted = result["confidence"] >= cfg.min_confidence
    if promoted:
        client.set_registered_model_alias(cfg.registered_model, cfg.alias, challenger.version)
    verb = "beats" if promoted else "does not beat"
    reason = (
        f"{verb} champion v{champion.version}: saves {result['saving']:+.3f} per applicant, "
        f"in {result['confidence']:.2f} of the resamples (needs {cfg.min_confidence:.2f})"
    )
    return Decision("promoted" if promoted else "refused", reason, result)


def summary(model: StoredModel, X, y, costs: Costs) -> dict:
    """Identity, threshold and held-out figures of one stored model, for the release manifest."""
    return model.identity | {"threshold": model.threshold, "held_out": assess(model, X, y, costs)}
