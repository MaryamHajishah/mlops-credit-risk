"""Copy the champion out of the registry so it can be baked into the API image."""

import argparse
import json
import shutil
from pathlib import Path

import mlflow
from mlflow.models import validate_serving_input
from mlflow.tracking import MlflowClient

EXAMPLE = "serving_input_example.json"  # written by log_model from the input example


def export(name: str = "credit-risk-sgc", alias: str = "champion", dst: str | Path = "dist/model") -> dict:
    dst = Path(dst)
    version = MlflowClient().get_model_version_by_alias(name, alias)  # fails before anything is removed
    if dst.exists():
        if any(dst.iterdir()) and not (dst / "release.json").exists():
            raise ValueError(f"{dst} is not an earlier export, refusing to replace it")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version.version}", dst_path=str(dst))
    try:
        check_example(dst)
    except Exception:
        shutil.rmtree(dst)  # leave no half export behind for the image build to pick up
        raise
    release = {"name": name, "version": str(version.version), "run_id": version.run_id}
    (dst / "release.json").write_text(json.dumps(release, indent=2))
    return release


def check_example(model_dir: Path) -> None:
    """Score the request stored with the model, as MLflow serving would. A model whose signature and
    code no longer agree fails here, before it reaches an image."""
    example = model_dir / EXAMPLE
    if not example.exists():
        raise ValueError(f"{model_dir} has no {EXAMPLE}; retrain the model to log one")
    validate_serving_input(str(model_dir), example.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dst", default="dist/model")
    print(export(dst=parser.parse_args().dst))
