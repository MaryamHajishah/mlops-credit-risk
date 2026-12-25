"""Put the released model into an empty registry as its champion, so that the next one has to beat it.

The folder is /app/model of the published image, copied out by scripts/released_model.py after its signature
was checked (record 0026). Only a changed `promotion.registered_model` may start without a champion. Every
other problem raises and stops the run: a missing or broken model must never look like "no champion yet".
"""

import argparse
import json
import re
from pathlib import Path

from mlflow.tracking import MlflowClient

from .config import Promotion, load_config
from .registry import load_pipeline, model_run_id


def restore(folder: str | Path, cfg: Promotion) -> str | None:
    """The restored version, or None when the released model has another registered name."""
    folder = Path(folder).resolve()
    release = json.loads((folder / "release.json").read_text())
    name, version, run_id = (release[key] for key in ("name", "version", "run_id"))
    if not (isinstance(name, str) and name and re.fullmatch("[1-9][0-9]*", str(version)) and run_id):
        raise ValueError(f"{folder / 'release.json'} does not name a model, a version and a run: {release}")
    if model_run_id(str(folder)) != run_id:
        raise ValueError(f"release.json names run {run_id}, but the model was trained by another one")
    load_pipeline(str(folder))  # with the allow-list of this repository; a type outside it raises
    if name != cfg.registered_model:
        return None

    client = MlflowClient()
    if client.search_model_versions(f"name='{name}'"):
        raise ValueError(f"the registry already has versions of {name}: restore into an empty one")
    if not client.search_registered_models(f"name='{name}'"):
        client.create_registered_model(name)
    # MLflow counts versions from 1. The numbers before the released one are used up and deleted, so the
    # model keeps its version and the next one gets a new number.
    for number in range(1, int(version) + 1):
        created = client.create_model_version(name, str(folder), run_id=run_id).version
        if int(created) != number:
            raise ValueError(f"the registry gave version {created} instead of {number}")
        if number < int(version):
            client.delete_model_version(name, str(number))
    client.set_model_version_tag(name, str(version), "decision", "restored from the published image")
    client.set_registered_model_alias(name, cfg.alias, str(version))
    return str(version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="the model folder of the published image")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    cfg = load_config(args.params).promotion
    version = restore(args.folder, cfg)
    if version is None:
        print(
            f"NO CHAMPION: promotion.registered_model is now {cfg.registered_model}, and the released model "
            "has another name. The first model to pass the gates is released without a comparison."
        )
    else:
        print(f"champion restored from the published image: {cfg.registered_model} version {version}")


if __name__ == "__main__":
    main()
