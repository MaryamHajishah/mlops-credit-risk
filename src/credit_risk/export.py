"""Copy the champion out of the registry so it can be baked into the API image, and write its manifest."""

import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from .config import load_config
from .registry import StoredModel, open_model

EXAMPLE = "serving_input_example.json"  # written by log_model from the input example


def export(
    name: str | None = None,
    alias: str | None = None,
    dst: str | Path = "dist/model",
    params: str | Path = "params.yaml",
) -> dict:
    """Name and alias come from the params file unless they are given.

    The new folder is complete and checked before the old one moves. If anything fails on the way, the
    earlier export is still there, unchanged."""
    if name is None or alias is None:
        promotion = load_config(params).promotion
        name, alias = name or promotion.registered_model, alias or promotion.alias
    dst = Path(dst)
    version = MlflowClient().get_model_version_by_alias(name, alias)  # fails before anything is written
    if dst.exists() and any(dst.iterdir()) and not (dst / "release.json").exists():
        raise ValueError(f"{dst} is not an earlier export, refusing to replace it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dst.name}-", dir=dst.parent) as work:  # the same disk as dst
        staged, earlier = Path(work) / "new", Path(work) / "earlier"
        staged.mkdir()
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}/{version.version}", dst_path=str(staged)
        )
        release = {"name": name, "version": str(version.version), "run_id": version.run_id}
        (staged / "release.json").write_text(json.dumps(release, indent=2))
        model = open_model(str(staged), release["version"])
        if model.run_id != release["run_id"]:
            raise ValueError(
                f"the registry names run {release['run_id']}, and the files are of {model.run_id}"
            )
        check_example(staged, model)
        if dst.exists():
            dst.rename(earlier)
        try:
            staged.rename(dst)
        except OSError:
            if earlier.exists():
                earlier.rename(dst)
            raise
    return release


def check_example(folder: Path, model: StoredModel) -> pd.DataFrame:
    """Decide on the request stored with the model. A model whose inputs and code no longer agree fails
    here, before it reaches an image."""
    example = folder / EXAMPLE
    if not example.exists():
        raise ValueError(f"{folder} has no {EXAMPLE}; retrain the model to log one")
    table = json.loads(example.read_text())["dataframe_split"]
    return model.decide(pd.DataFrame(table["data"], columns=table["columns"]))


def main() -> None:
    from .release import write_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--dst", default="dist/model")
    parser.add_argument("--runs", default="dist/runs.jsonl", help="the decision that made this champion")
    parser.add_argument("--manifest", default="dist/manifest.json")
    args = parser.parse_args()
    release = export(dst=args.dst, params=args.params)
    manifest = write_manifest(args.dst, args.runs, args.params, args.manifest)
    print(f"{release['name']} v{release['version']} of run {release['run_id']} is in {args.dst}")
    print(
        f"{args.manifest}: {manifest['outcome']}, held-out cost {manifest['winner']['held_out']['cost']:.3f}"
    )


if __name__ == "__main__":
    main()
