"""The released model becomes the champion in CI, or the run stops. No Docker and no network: `docker` and
`gh` are small stand-ins on the PATH."""

import json
import shutil
import subprocess
import sys

import mlflow
import pytest
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from skops.io.exceptions import UntrustedTypesFoundException

from conftest import ROOT
from conftest import release as run
from credit_risk.config import load_config
from credit_risk.export import export
from credit_risk.registry import champion_version, model_run_id
from credit_risk.restore import main, restore
from credit_risk.schema import PROTECTED
from credit_risk.serve import ModelStore
from test_registry import planted_champion  # noqa: F401, a fixture

sys.path.insert(0, str(ROOT / "scripts"))
import released_model  # noqa: E402

NAME = "credit-risk-sgc"
DIGEST = "sha256:" + "a" * 64
FILES = released_model.files


def empty_registry(tmp_path, empty) -> None:
    """Switch to a registry without any model, as every CI run starts. Creating its tables takes seconds,
    so each test gets a copy of one empty file."""
    mlflow.set_tracking_uri(f"sqlite:///{shutil.copy(empty, tmp_path / 'next.db')}")


@pytest.fixture(scope="module")
def empty(tmp_path_factory):
    path = tmp_path_factory.mktemp("empty") / "mlflow.db"
    MlflowClient(f"sqlite:///{path}").search_registered_models()
    return path


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    """A folder that outlives one test: the released model is trained once and then copied."""
    return tmp_path_factory.mktemp("released") / "model"


def release(folder, version: str) -> None:
    """Give an exported model another version number, as a later release would have."""
    path = folder / "release.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"version": version}, indent=2))


@pytest.fixture
def released(workspace, tmp_path, empty, shelf):
    """The model folder of a published image, version 3, and an empty registry."""
    if not shelf.exists():
        run(workspace)
        export(dst=shelf)
        release(shelf, "3")
    empty_registry(tmp_path, empty)
    return shutil.copytree(shelf, tmp_path / "released")


def promotion(workspace):
    return load_config(workspace).promotion


def finish(tmp_path, result, folder) -> None:
    export(dst=tmp_path / "model")
    (tmp_path / "runs.jsonl").write_text(json.dumps(result) + "\n")
    released_model.check(folder, tmp_path / "model", tmp_path / "runs.jsonl")


def test_a_refused_challenger_leaves_the_released_model_byte_for_byte(released, workspace, tmp_path, capsys):
    assert restore(released, promotion(workspace)) == "3"
    result = run(workspace)
    assert result["registered"] and not result["promoted"] and result["version"] == "4"
    assert "does not beat champion v3: saves +0.000" in result["reason"]
    finish(tmp_path, result, released)
    assert FILES(tmp_path / "model") == FILES(released)
    assert ModelStore(str(tmp_path / "model"), 60).get().version == "3"
    assert "keeps the released model, version 3" in capsys.readouterr().out


def test_a_better_challenger_gets_a_new_version(workspace, edit, tmp_path, empty, capsys):
    edit("features.exclude", [*PROTECTED, "status"])  # the released model lacks its best answer
    edit("gates.min_brier_skill", 0.0)
    edit("gates.min_saving_confidence", 0.5)
    first = run(workspace)
    export(dst=tmp_path / "released")
    release(tmp_path / "released", "3")
    empty_registry(tmp_path, empty)
    edit("features.exclude", list(PROTECTED))
    restore(tmp_path / "released", promotion(workspace))
    result = run(workspace)
    assert result["promoted"] and "beats champion v3" in result["reason"]
    finish(tmp_path, result, tmp_path / "released")
    served = ModelStore(str(tmp_path / "model"), 60).get()
    assert served.version == "4" and served.run_id == result["run_id"] != first["run_id"]
    assert "version 4, before 3" in capsys.readouterr().out


def test_a_refused_model_that_would_reach_the_image_stops_the_run(released, workspace, tmp_path):
    restore(released, promotion(workspace))
    finish(tmp_path, run(workspace), released)
    (tmp_path / "model" / "model.skops").write_bytes(b"other")
    with pytest.raises(SystemExit, match=r"these files changed: \['model.skops'\]"):
        released_model.check(released, tmp_path / "model", tmp_path / "runs.jsonl")


def test_a_promotion_that_keeps_the_version_stops_the_run(released, workspace, tmp_path):
    restore(released, promotion(workspace))
    with pytest.raises(SystemExit, match="a new model was promoted, but"):
        finish(tmp_path, run(workspace) | {"promoted": True}, released)


def test_another_registered_name_starts_without_a_champion(released, workspace, edit, monkeypatch, capsys):
    edit("promotion.registered_model", "credit-risk-next")
    monkeypatch.setattr("sys.argv", ["restore", str(released), "--params", str(workspace)])
    main()
    assert "NO CHAMPION: promotion.registered_model is now credit-risk-next" in capsys.readouterr().out
    result = run(workspace)
    assert result["promoted"] and result["reason"] == "first model to pass the gates"


def broken(folder, kind: str) -> None:
    path = folder / "release.json"
    release = json.loads(path.read_text())
    if kind == "no folder":
        shutil.rmtree(folder)
    elif kind == "no release.json":
        path.unlink()
    elif kind == "not json":
        path.write_text("{")
    elif kind == "no version":
        path.write_text(json.dumps({k: v for k, v in release.items() if k != "version"}))
    elif kind == "version 0":
        path.write_text(json.dumps(release | {"version": "0"}))
    elif kind == "no name":
        path.write_text(json.dumps(release | {"name": ""}))
    elif kind == "another run":
        path.write_text(json.dumps(release | {"run_id": "f" * 32}))
    elif kind == "no MLmodel":
        (folder / "MLmodel").unlink()
    elif kind == "no model":
        (folder / "model.skops").unlink()
    elif kind == "damaged model":
        (folder / "model.skops").write_bytes(b"not a model")


@pytest.mark.parametrize("name", [NAME, "credit-risk-next"])  # a new name excuses nothing else
@pytest.mark.parametrize(
    "kind",
    [
        "no folder",
        "no release.json",
        "not json",
        "no version",
        "version 0",
        "no name",
        "another run",
        "no MLmodel",
        "no model",
        "damaged model",
    ],
)
def test_a_missing_or_unreadable_champion_stops_the_run(released, workspace, edit, monkeypatch, kind, name):
    edit("promotion.registered_model", name)
    broken(released, kind)
    monkeypatch.setattr("sys.argv", ["restore", str(released), "--params", str(workspace)])
    with pytest.raises(Exception):  # noqa: B017, each case has its own type and none may be swallowed
        main()
    assert MlflowClient().search_registered_models() == []


def test_a_champion_with_a_type_outside_the_list_stops_the_run(
    planted_champion,  # noqa: F811
    workspace,
    tmp_path,
    empty,
):
    with pytest.raises(UntrustedTypesFoundException, match="Planted"):
        export(dst=tmp_path / "released")  # it is refused here already, so the folder is made by hand
    (tmp_path / "released").mkdir()
    uri = f"models:/{NAME}/{planted_champion}"
    mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=str(tmp_path / "released"))
    names = {"name": NAME, "version": "3", "run_id": model_run_id(uri)}
    (tmp_path / "released" / "release.json").write_text(json.dumps(names))
    empty_registry(tmp_path, empty)
    with pytest.raises(UntrustedTypesFoundException, match="Planted"):
        restore(tmp_path / "released", promotion(workspace))
    assert MlflowClient().search_registered_models() == []


def test_only_an_empty_registry_is_filled(released, workspace):
    run(workspace)
    with pytest.raises(ValueError, match="already has versions"):
        restore(released, promotion(workspace))
    assert champion_version(MlflowClient(), NAME, "champion") == "1"


def test_a_registry_error_is_not_an_empty_registry(released, workspace, monkeypatch):
    def down(*_, **__):
        raise MlflowException("registry is down")

    monkeypatch.setattr(MlflowClient, "search_model_versions", down)
    with pytest.raises(MlflowException, match="registry is down"):
        restore(released, promotion(workspace))


# What the stand-ins do. FAIL names the step that goes wrong.
STAND_IN = f"""#!{sys.executable}
import json, os, pathlib, sys
words = [pathlib.Path(sys.argv[0]).name, *sys.argv[1:]]
with open(os.environ["CALLS"], "a") as f:
    f.write(json.dumps(words) + "\\n")
step = next(s for s in ("inspect", "verify", "pull", "create", "cp", "rm") if s in words)
if os.environ.get("FAIL") == step:
    sys.exit(f"{{step}} failed")
if step == "inspect":
    print(os.environ.get("MANIFEST", json.dumps({{"digest": "{DIGEST}"}})))
elif step == "create":
    print("box")
elif step == "cp":
    out = pathlib.Path(words[-1])
    out.mkdir()
    if os.environ.get("FAIL") != "empty":
        (out / "release.json").write_text(json.dumps({{"name": "m", "version": "3", "run_id": "r"}}))
"""


@pytest.fixture
def fetch(tmp_path):
    """fetch(FAIL="verify") runs the script with that step broken: (result, calls, folder)."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("docker", "gh"):
        (tools / name).write_text(STAND_IN)
        (tools / name).chmod(0o755)

    def _fetch(**settings):
        calls, folder = tmp_path / "calls", tmp_path / "out" / "model"
        script = ROOT / "scripts" / "released_model.py"
        done = subprocess.run(
            [sys.executable, str(script), "fetch", "Owner/Repo", str(folder)],
            env={"PATH": str(tools), "CALLS": str(calls)} | settings,
            capture_output=True,
            text=True,
        )
        lines = calls.read_text().splitlines() if calls.exists() else []
        return done, [json.loads(line) for line in lines], folder

    return _fetch


def test_the_image_is_verified_before_anything_is_taken_from_it(fetch):
    done, calls, folder = fetch()
    assert done.returncode == 0, done.stderr
    assert DIGEST in done.stdout and "provenance verified" in done.stdout and "'version': '3'" in done.stdout
    steps = [" ".join(call[:3]) for call in calls]
    pinned = f"ghcr.io/owner/repo@{DIGEST}"
    assert steps == [
        "docker buildx imagetools",
        "gh attestation verify",
        "docker pull --quiet",
        "docker create " + pinned,
        "docker cp box:/app/model",
        "docker rm box",
    ]
    verify = " ".join(calls[1])
    for expected in (
        f"oci://{pinned}",
        "--repo Owner/Repo",
        "--signer-workflow Owner/Repo/.github/workflows/ci.yml",
        "--source-ref refs/heads/main",
        "--predicate-type https://slsa.dev/provenance/v1",
    ):
        assert expected in verify
    assert (folder / "release.json").exists()


def test_a_bad_signature_stops_the_run(fetch, workspace):
    done, calls, folder = fetch(FAIL="verify")
    assert done.returncode != 0 and "STOP" in done.stderr and "verify failed" in done.stderr
    assert not [call for call in calls if call[1] in ("pull", "create", "cp")]  # nothing was taken from it
    assert not folder.exists()
    with pytest.raises(FileNotFoundError):  # and the next step does not read it as "no champion"
        restore(folder, promotion(workspace))


@pytest.mark.parametrize(
    "settings",
    [
        {"FAIL": "inspect"},  # no image, or no registry
        {"MANIFEST": "{}"},
        {"FAIL": "pull"},
        {"FAIL": "create"},
        {"FAIL": "cp"},
        {"FAIL": "empty"},  # an image without release.json
        {"PATH": "/nowhere"},  # docker is not installed
    ],
)
def test_a_missing_image_stops_the_run_and_leaves_no_folder(fetch, settings):
    done, calls, folder = fetch(**settings)
    assert done.returncode != 0 and "STOP" in done.stderr
    assert not folder.exists()
    if any(call[:2] == ["docker", "create"] for call in calls) and settings.get("FAIL") != "create":
        assert calls[-1] == ["docker", "rm", "box"]


def test_ci_restores_the_champion_before_the_pipeline():
    """The steps of the job `train`, in this order, and without a way to pass over a failure."""
    job = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]["train"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    order = [
        "released_model.py fetch",
        "credit_risk.restore",
        "make pipeline export",
        "released_model.py check",
    ]
    assert sorted(order, key=commands.index) == order
    assert not [step for step in job["steps"] if "continue-on-error" in step] and "||" not in commands
    assert set(job["permissions"].values()) == {"read"}
