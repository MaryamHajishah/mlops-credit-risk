"""Copy the champion out of the registry so it can be baked into the API image."""

import argparse
import json
import shutil
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient


def export(name: str = "credit-risk", alias: str = "champion", dst: str | Path = "dist/model") -> dict:
    dst = Path(dst)
    version = MlflowClient().get_model_version_by_alias(name, alias)  # fails before anything is removed
    if dst.exists():
        if any(dst.iterdir()) and not (dst / "release.json").exists():
            raise ValueError(f"{dst} is not an earlier export, refusing to replace it")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}/{version.version}", dst_path=str(dst))
    release = {"name": name, "version": str(version.version), "run_id": version.run_id}
    (dst / "release.json").write_text(json.dumps(release, indent=2))
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dst", default="dist/model")
    print(export(dst=parser.parse_args().dst))
