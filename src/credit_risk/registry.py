"""Champion lookup and the promotion decision."""

from dataclasses import dataclass
from pathlib import Path

import mlflow
import skops.io
from mlflow.models import Model
from mlflow.tracking import MlflowClient

from .config import Costs, Promotion
from .evaluate import cost_per_row, paired_bootstrap

LEGACY_THRESHOLD = 0.5  # used for a champion that was logged without its own threshold

# skops refuses types it does not know. Gradient boosting needs scikit-learn's tree storage.
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


@dataclass(frozen=True)
class Decision:
    promoted: bool
    reason: str
    comparison: dict[str, float]


def champion_version(client: MlflowClient, name: str, alias: str) -> str | None:
    """Version behind the alias, or None if there is none yet.

    Reading the alias map means "no champion" is a value, not an exception. Any real error (registry
    down, no permission) reaches the caller, so an outage can never look like an empty registry.
    """
    version = client.get_registered_model(name).aliases.get(alias)
    return None if version is None else str(version)


def model_metadata(uri: str) -> dict:
    """Read from the model's own MLmodel file. get_model_info() would ask the tracking store as well,
    and the image has none."""
    return Model.load(uri).metadata or {}


def model_run_id(uri: str) -> str | None:
    """The run that trained the model. A version number does not identify it: every registry starts at 1."""
    return Model.load(uri).run_id


def load_pipeline(uri: str):
    """Load a skops model with the allow-list above. mlflow.sklearn.load_model() would trust the list
    written inside the model file, so a tampered file could allow anything."""
    folder = Path(uri) if Path(uri).is_dir() else Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    return skops.io.load(folder / "model.skops", trusted=TRUSTED_TYPES)


def promote_if_better(
    client: MlflowClient, cfg: Promotion, costs: Costs, version: str, X, y, challenger_cost
) -> Decision:
    """Move the alias only if the challenger costs less than the champion on the same rows.

    The champion is loaded and scored again here. Comparing with a metric stored by an older run would
    be wrong as soon as the data, the split or the seed changes. If the split did change, the champion
    has already seen some of these rows, which favours it: the error is on the safe side.

    A champion file with a type outside the allow-list stops the run, and the alias stays.
    """
    name, alias = cfg.registered_model, cfg.alias
    current = champion_version(client, name, alias)
    if current is None:
        client.set_registered_model_alias(name, alias, version)
        return Decision(True, "first model to pass the gates", {})

    uri = f"models:/{name}/{current}"
    threshold = model_metadata(uri).get("threshold", LEGACY_THRESHOLD)
    proba = load_pipeline(uri).predict_proba(X)[:, 1]
    result = paired_bootstrap(cost_per_row(y, proba, threshold, costs), challenger_cost)

    promoted = result["confidence"] >= cfg.min_confidence
    if promoted:
        client.set_registered_model_alias(name, alias, version)
    verb = "beats" if promoted else "does not beat"
    reason = (
        f"{verb} champion v{current}: saves {result['saving']:+.3f} per applicant, "
        f"confidence {result['confidence']:.2f} (needs {cfg.min_confidence:.2f})"
    )
    return Decision(promoted, reason, result)
