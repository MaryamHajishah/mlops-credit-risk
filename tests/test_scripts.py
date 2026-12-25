"""The commands that check a running service, and the deployment. No Docker, no cluster and no network."""

import json
import os
import subprocess
import sys

import pandas as pd
import pytest
import yaml

import credit_risk.demo as demo
import credit_risk.serve as serve
import credit_risk.train as train
from conftest import ROOT
from credit_risk.export import export
from credit_risk.release import write_manifest

sys.path.insert(0, str(ROOT / "scripts"))
import deploy  # noqa: E402
import planted_faults  # noqa: E402
import smoke  # noqa: E402
import traffic  # noqa: E402

RUN = "a" * 32
ANSWER = {
    "request_id": "c85fc560-e1f2-4c64-b3b7-c818b41c77d1",
    "default_probability": 0.08,
    "decision": "approve",
    "threshold": 1 / 6,
    "model_version": "1",
    "model_run_id": RUN,
    "unsupported_answers": [],
    "reasons": [{"feature": "duration", "value": 24, "effect": 0.02}],
}


def test_a_complete_answer_has_no_problem():
    assert smoke.wrong(ANSWER) == []
    assert smoke.wrong(ANSWER | {"unsupported_answers": ["purpose"], "decision": "review"}) == []


@pytest.mark.parametrize("score", [1 / 6 - 1e-12, 1 / 6, 1 / 6 + 1e-12])
def test_the_cutoff_itself_means_review(score):
    right = "review" if score >= 1 / 6 else "approve"
    wrong = "approve" if right == "review" else "review"
    assert smoke.wrong(ANSWER | {"default_probability": score, "decision": right}) == []
    assert smoke.wrong(ANSWER | {"default_probability": score, "decision": wrong})


@pytest.mark.parametrize(
    "key", ["request_id", "default_probability", "decision", "threshold", "model_version"]
)
def test_a_missing_field_is_a_problem(key):
    assert smoke.wrong({k: v for k, v in ANSWER.items() if k != key})


@pytest.mark.parametrize(
    "change",
    [
        {"default_probability": 1.1, "decision": "review"},
        {"default_probability": True, "decision": "review"},
        {"default_probability": "0.08"},
        {"decision": "maybe"},
        {"unsupported_answers": ["purpose"]},  # and still approved
        {"reasons": [ANSWER["reasons"][0]] * 4},
        {"reasons": [{"feature": "duration"}]},
    ],
)
def test_a_wrong_answer_is_a_problem(change):
    assert smoke.wrong(ANSWER | change)


@pytest.fixture
def live(workspace, tmp_path):
    """The address of the real API with an exported model, and the manifest of its release."""
    (tmp_path / "runs.jsonl").write_text(json.dumps(train.run(workspace, promote=True)))
    export(dst=tmp_path / "model", params=workspace)
    write_manifest(tmp_path / "model", tmp_path / "runs.jsonl", workspace, tmp_path / "manifest.json")
    serve.recent_scores.clear()
    with demo.serving(tmp_path / "model") as url:
        yield url, tmp_path / "manifest.json"


def run(monkeypatch, module, *arguments) -> int | str | None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, arguments)])
    try:
        module.main()
    except SystemExit as stopped:
        return stopped.code
    return 0


def test_the_running_service_has_to_be_the_winner(live, monkeypatch, capsys):
    url, manifest = live
    assert run(monkeypatch, smoke, url, "--manifest", manifest) == 0
    assert "ok    released run: " in capsys.readouterr().out
    right = json.loads(manifest.read_text())
    for name, other in (("run_id", "b" * 32), ("version", "2"), ("threshold", 0.1667)):
        manifest.write_text(json.dumps(right | {"winner": right["winner"] | {name: other}}))
        assert run(monkeypatch, smoke, url, "--manifest", manifest) == 1
        assert f"FAIL  released {name.removesuffix('_id')}" in capsys.readouterr().out


def test_traffic_counts_every_answer(live, workspace, monkeypatch, capsys):
    data = ("--data", workspace.parent / "credit.csv", "--rows", 12)
    assert run(monkeypatch, traffic, live[0], *data, "--shift") == 0
    assert "sent 12 applicants: 12 x HTTP 200" in capsys.readouterr().out
    statuses = iter([200] * 10 + [500, 422])
    monkeypatch.setattr(traffic, "call", lambda *_: (next(statuses), "{}"))
    assert run(monkeypatch, traffic, live[0], *data) == 1
    assert "10 x HTTP 200, 1 x HTTP 422, 1 x HTTP 500" in capsys.readouterr().out


def test_the_demo_runs_alone_and_touches_nothing_outside(tmp_path):
    """In a folder of its own, as a visitor starts it. The registry of the environment is not opened."""
    (tmp_path / "params.yaml").write_text((ROOT / "params.yaml").read_text())
    outside = f"sqlite:///{tmp_path / 'mine.db'}"
    done = subprocess.run(
        [sys.executable, "-m", "credit_risk.demo"],
        cwd=tmp_path,
        env=os.environ | {"MLFLOW_TRACKING_URI": outside, "MLFLOW_REGISTRY_URI": outside},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "challenger: REFUSED" in done.stdout and "120 of 120 live decisions match" in done.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dist", "params.yaml"]
    manifest = json.loads((tmp_path / "dist" / "demo" / "manifest.json").read_text())
    assert manifest["outcome"] == "refused" and "does not beat champion v1" in manifest["reason"]
    better = json.loads((tmp_path / "dist" / "demo" / "better" / "manifest.json").read_text())
    assert "challenger: ACCEPTED" in done.stdout and done.stdout.count("live decisions match") == 2
    assert better["outcome"] == "promoted" and better["winner"]["version"] == "3"
    assert better["incumbent"]["run_id"] == manifest["winner"]["run_id"]


def story() -> dict:
    """What the demo compares, for one applicant, without any fault."""
    winner = {"run_id": RUN, "held_out": {"cost": 0.1}}
    decided = {"score": [0.08], "review": [False]}
    return {
        "manifest": {"outcome": "refused", "winner": winner},
        "first": {"run_id": RUN},
        "second": {"promoted": False, "reason": "", "cost": 0.5},
        "audited": f"RELEASED MODEL: m v1 of run {RUN}\nreleased model at 1/6  0.100",
        "ready": {"model_run_id": RUN},
        "answers": [ANSWER],
        "own": pd.DataFrame(decided),
    }


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"second": {"promoted": True, "reason": "beats", "cost": 0.5}}, "was not refused"),
        ({"ready": {"model_run_id": "b"}}, "/ready names run b"),
        ({"audited": f"RELEASED MODEL: m v1 of run b\n0.100 {RUN}"}, "the audit names run b"),
        ({"audited": f"RELEASED MODEL: m v1 of run {RUN}\n0.650"}, "another cost"),
        ({"answers": [ANSWER | {"model_run_id": "b"}]}, "answer 0 names run b"),
        ({"answers": [ANSWER | {"decision": "review"}]}, "decide differently"),
        ({"answers": [ANSWER | {"default_probability": 0.0801}]}, "decide differently"),
        ({"second": {"promoted": False, "reason": "", "cost": 0.1}}, "proves nothing"),
    ],
)
def test_the_demo_sees_a_disagreement(change, problem):
    assert demo.disagreements(**story()) == []
    (found,) = demo.disagreements(**story() | change)
    assert problem in found


def test_the_demo_needs_the_better_model_to_be_accepted():
    """A check that refuses every model passes the first comparison of the demo, and must fail the second."""
    second = {"run_id": RUN, "promoted": True, "reason": "", "cost": 0.1}
    right = story() | {"first": {"run_id": "b", "cost": 0.5}, "second": second, "accepted": True}
    right["manifest"] = right["manifest"] | {"outcome": "promoted"}
    assert demo.disagreements(**right) == []
    (found,) = demo.disagreements(**right | {"second": second | {"promoted": False, "reason": "no"}})
    assert found == "the better model was not accepted: no"
    assert "names run b" in " ".join(demo.disagreements(**right | {"ready": {"model_run_id": "b"}}))


# docker, kind and kubectl in one small stand-in. The "cluster" is a file with the image of the template.
# STUCK keeps the old pods, as a template that never changes does. OTHER serves a model from elsewhere.
STAND_IN = f"""#!{sys.executable}
import json, os, pathlib, re, sys
tool, words = pathlib.Path(sys.argv[0]).name, sys.argv[1:]
state = pathlib.Path(os.environ["STATE"])
db = json.loads(state.read_text())
db["calls"].append([tool, *words])
fail = os.environ.get("FAIL")
if fail and fail in words:
    sys.exit("failed")
if words[:2] == ["image", "inspect"]:
    print("sha256:" + db["ids"][words[-1]] * 64)
elif words[0] == "tag":
    db["images"][words[2]] = words[1]
elif words[0] == "run":
    print(json.dumps({{"run_id": "run-of-" + db["images"][words[4]]}}))
elif words[:2] == ["get", "clusters"]:
    print("credit-risk")
elif words[:2] == ["load", "docker-image"]:
    db["loaded"].append(words[2])
elif tool == "kubectl":
    words = words[4:]  # after the context and the namespace
    if words[0] == "apply" and not (os.environ.get("STUCK") and db["image"]):
        db["image"] = re.search(r"image: (\\S+)", sys.stdin.read())[1]
    elif words[:2] == ["get", "deployment"]:
        print(json.dumps({{"spec": {{"replicas": 2}}}}))
    elif words[:2] == ["get", "pods"]:
        spec = {{"containers": [{{"image": db["image"]}}]}}
        pods = [{{"metadata": {{"name": n}}, "spec": spec}} for n in ("pod-1", "pod-2")]
        pods.append({{"metadata": {{"name": "old", "deletionTimestamp": "now"}}, "spec": spec}})
        print(json.dumps({{"items": pods}}))
    elif words[0] == "exec":
        served = os.environ.get("OTHER") or "run-of-" + db["images"][db["image"]]
        print(json.dumps({{"model_run_id": served}}))
state.write_text(json.dumps(db))
"""


@pytest.fixture
def cluster(tmp_path):
    """cluster("A", "B", STUCK="1") deploys these images: (result, what the cluster ended up with)."""
    tools, state = tmp_path / "bin", tmp_path / "state.json"
    tools.mkdir()
    for name in ("docker", "kind", "kubectl"):
        (tools / name).write_text(STAND_IN)
        (tools / name).chmod(0o755)

    def _cluster(*images, **settings):
        new = {"ids": {"A": "a", "B": "b"}, "images": {}, "loaded": [], "image": None, "calls": []}
        state.write_text(json.dumps(new))
        done = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "deploy.py"), *images],
            env={"PATH": str(tools), "STATE": str(state)} | settings,
            capture_output=True,
            text=True,
        )
        return done, json.loads(state.read_text())

    return _cluster


def test_each_image_gets_its_own_template_and_every_replica_is_checked(cluster):
    done, state = cluster("A", "B", "A")
    assert done.returncode == 0, done.stderr
    a, b = "credit-risk-api:" + "a" * 12, "credit-risk-api:" + "b" * 12
    assert state["loaded"] == [a, b, a] and state["image"] == a
    checks = [line.split(": ", 1)[1] for line in done.stdout.splitlines() if line.startswith("ok")]
    expected = [f"image {image}, model run run-of-{name}" for image, name in ((a, "A"), (b, "B"), (a, "A"))]
    assert checks == [line for line in expected for _ in range(2)]  # two replicas each time


@pytest.mark.parametrize(
    ("images", "settings", "problem"),
    [
        (("A", "B"), {"STUCK": "1"}, "replicas of credit-risk-api:bbbb"),  # the pods were not replaced
        (("A",), {"OTHER": "run-of-B"}, "with run run-of-A are wanted"),
        (("A",), {"FAIL": "rollout"}, "failed"),
        (("A",), {"FAIL": "load"}, "failed"),
        ((), {}, "Usage"),
    ],
)
def test_a_deployment_that_did_not_happen_is_a_failure(cluster, images, settings, problem):
    done, _ = cluster(*images, **settings)
    assert done.returncode != 0 and problem in done.stderr


def test_the_template_names_no_image_that_exists():
    documents = list(yaml.safe_load_all(deploy.TEMPLATE.read_text()))
    (pod,) = (d["spec"]["template"]["spec"] for d in documents if d["kind"] == "Deployment")
    assert [c["image"] for c in pod["containers"]] == [deploy.PLACEHOLDER]
    assert "image: credit-risk-api:1" in deploy.manifest("credit-risk-api:1")


@pytest.mark.parametrize("fault", planted_faults.FAULTS, ids=lambda fault: fault.name)
def test_every_planted_fault_still_fits_the_code(fault):
    """Code that moved would leave the fault out, and then nothing would be tested."""
    text = (ROOT / fault.file).read_text()
    assert text.count(fault.old) == 1
    compile(text.replace(fault.old, fault.new), fault.file, "exec")
    for test in fault.tests:
        path, name = test.split("::")
        assert f"def {name}(" in (ROOT / path).read_text()


def test_a_fault_that_no_test_sees_is_a_failure(monkeypatch, capsys):
    same = planted_faults.FAULTS[0]
    results = {None: (0, "1 passed"), same: (0, "1 passed")}
    monkeypatch.setattr(planted_faults, "outcome", lambda fault: results[fault])
    assert planted_faults.main([same]) == 1 and "NOT CAUGHT" in capsys.readouterr().out
    results[same] = (2, "error while collecting")  # a test that could not start has seen nothing
    assert planted_faults.main([same]) == 1 and "NOT CAUGHT" in capsys.readouterr().out
    results[same] = (1, "1 failed")
    assert planted_faults.main([same]) == 0 and "1 of 1 planted faults" in capsys.readouterr().out
    results[None] = (1, "1 failed")  # the tests fail without any fault, so they say nothing about one
    assert planted_faults.main([same]) == 1
