"""The release manifest: which model is released, which one it was compared with, and what each decides.

It is made from the exported files. The model in the export folder is opened and scored on the held-out rows,
and the last decision counts only if it named this same model as the winner. So a refused challenger cannot
lend its figures to the model that stayed."""

import hashlib
import json
from pathlib import Path

from .config import load_config
from .registry import StoredModel, open_model, recipe_sha256, summary
from .train import load_split

UNAVAILABLE = "unavailable: this model was stored before version 2.0.0, without its recipe"
BY_HAND = "champion set outside the last run"


def exported(folder: str | Path) -> tuple[dict, StoredModel]:
    """The exported model and its release.json, which must describe each other."""
    path = Path(folder) / "release.json"
    if not path.is_file():
        raise ValueError(f"there is no exported model in {folder}: run `make export` first")
    release = json.loads(path.read_text())
    model = open_model(str(folder), str(release["version"]))
    if model.run_id != release["run_id"]:
        raise ValueError(f"release.json names run {release['run_id']}, and the model is of {model.run_id}")
    return release, model


def last_run(path: str | Path) -> dict | None:
    lines = Path(path).read_text().splitlines() if Path(path).is_file() else []
    return json.loads(lines[-1]) if lines else None


def split_identity(cfg, held_out, sha: str) -> dict:
    rows = ",".join(map(str, held_out.index)).encode()
    return {
        "dataset_sha256": sha,
        "test_size": cfg.data.test_size,
        "random_state": cfg.data.random_state,
        "held_out_rows": len(held_out),
        "held_out_sha256": hashlib.sha256(rows).hexdigest(),
    }


def manifest(folder: str | Path, runs: str | Path, params: str | Path = "params.yaml") -> dict:
    cfg = load_config(params)
    (_, held_out, _, outcomes), _, sha, _ = load_split(cfg)
    release, model = exported(folder)
    if release["name"] != cfg.promotion.registered_model:
        raise ValueError(
            f"{folder} has {release['name']}, and {params} names {cfg.promotion.registered_model}"
        )
    winner = summary(model, held_out, outcomes, cfg.costs) | {
        "recipe": model.recipe or UNAVAILABLE,
        "recipe_sha256": recipe_sha256(model.recipe) if model.recipe else UNAVAILABLE,
        "development": model.development or UNAVAILABLE,
    }
    result = {
        "schema": 1,
        "registered_model": release["name"],
        "alias": cfg.promotion.alias,
        "outcome": BY_HAND,
        "reason": "no decision of the last run made this model the champion",
        "incumbent": None,
        "challenger": None,
        "winner": winner,
        "split": split_identity(cfg, held_out, sha),
    }
    last = last_run(runs)
    named = last and last["winner"] and (last["winner"]["run_id"], last["winner"]["version"])
    if named == (model.run_id, model.version):
        for key in ("artifact_sha256", "threshold", "held_out"):
            if last["winner"][key] != winner[key]:
                raise ValueError(
                    f"the exported model differs from the winner of the last run: {key} was "
                    f"{last['winner'][key]} and is {winner[key]}"
                )
        result |= {key: last[key] for key in ("outcome", "reason", "incumbent")}
        result["challenger"] = last["challenger"] | {
            "recipe": last["recipe"],
            "recipe_sha256": recipe_sha256(last["recipe"]),
            "development": last["development"],
        }
    return result


def write_manifest(
    folder: str | Path = "dist/model",
    runs: str | Path = "dist/runs.jsonl",
    params: str | Path = "params.yaml",
    out: str | Path = "dist/manifest.json",
) -> dict:
    if Path(folder).resolve() in Path(out).resolve().parents:
        raise ValueError("the manifest is not part of the model: write it outside the model folder")
    result = manifest(folder, runs, params)
    Path(out).write_text(json.dumps(result, indent=2) + "\n")
    return result
