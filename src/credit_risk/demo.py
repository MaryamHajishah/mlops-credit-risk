"""Watch a weaker model lose, then check that everybody names the same winner.

    make demo

Two models are trained on made-up applicants in dist/demo, with their own registry. The second one does not
get an answer that matters. It passes every fixed check, and is refused because the first one is cheaper.
Then the exported file, the release manifest, the audit and a live API have to name the same winner, and
every live decision has to be that of the file. The exit code is 1 if anything disagrees.
"""

import json
import logging
import os
import re
import shutil
import socket
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml

from .schema import CATEGORICAL, COLUMNS, FEATURES, NUMERIC, PROTECTED, TARGET

HIDDEN = "status"  # besides the duration, the only answer with a signal in the made-up data


def synthetic_frame(n: int = 600, seed: int = 1) -> pd.DataFrame:
    """Valid rows under the real contract, with a learnable signal. No network, no real data.

    Long loans and an overdrawn account make `bad` likely, so a correct model must give the risky
    applicant a higher probability than the safe one.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.choice(levels, n) for c, levels in CATEGORICAL.items()})
    df["duration"] = rng.integers(4, 72, n)
    df["amount"] = rng.integers(250, 18000, n)
    df["age"] = rng.integers(19, 75, n)
    risk = 0.06 * df["duration"] + 2.0 * (df["status"] == "< 0 DM") + rng.normal(0, 0.6, n)
    df[TARGET] = np.where(risk > np.quantile(risk, 0.7), "bad", "good")
    df[list(NUMERIC)] = df[list(NUMERIC)].astype(float)
    return df[[*COLUMNS, TARGET]]


def isolate(folder: Path, params: Path) -> None:
    """A new folder with its own data, settings and registry. Nothing outside it is read or changed later."""
    settings = yaml.safe_load(params.read_text())
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    os.chdir(folder)
    for name in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        os.environ.pop(name, None)
    uri = f"sqlite:///{folder / 'mlflow.db'}"
    os.environ["MLFLOW_TRACKING_URI"] = os.environ["MLFLOW_REGISTRY_URI"] = uri
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    synthetic_frame().to_csv("credit.csv", index=False)
    settings["data"].update(path="credit.csv", sha256=None)
    settings["features"]["exclude"] = list(PROTECTED)
    settings["selection"].update(candidates=["logistic_regression"], folds=3, repeats=2)
    settings["fairness"]["penalties"] = [0, 0.3]
    Path("params.yaml").write_text(yaml.safe_dump(settings))


def release_one() -> dict:
    """The steps of `make pipeline export`."""
    from . import release, select, train
    from .export import export

    select.run(out="selection.json")
    result = train.run(selection="selection.json")
    Path("runs.jsonl").write_text(json.dumps(result) + "\n")
    export(dst="model")
    release.write_manifest("model", "runs.jsonl", "params.yaml", "manifest.json")
    return result


def ask(url: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as answer:
        return json.load(answer)


@contextmanager
def serving(folder: Path):
    """The real API on a free local port, with an exported model folder as in the image."""
    import uvicorn

    from . import serve

    before, serve.store = serve.store, serve.ModelStore(str(folder), 3600)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(serve.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.1)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        serve.store = before


def disagreements(manifest: dict, first: dict, second: dict, audited: str, ready, answers, own) -> list[str]:
    """Every way in which the export, the manifest, the audit and the live API could mean another model."""
    winner, found = manifest["winner"], []
    if second["promoted"] or manifest["outcome"] != "refused":
        found.append(f"the weaker model was not refused: {second['reason']}")
    names = {
        "the first model": first["run_id"],
        "the manifest": winner["run_id"],
        "the audit": re.search(r"^RELEASED MODEL: .* of run (\S+)", audited, re.M)[1],
        "/ready": ready["model_run_id"],
        **{f"answer {i}": a["model_run_id"] for i, a in enumerate(answers)},
    }
    found += [f"{who} names run {run}" for who, run in names.items() if run != first["run_id"]]
    if f"{winner['held_out']['cost']:.3f}" not in audited:
        found.append("the audit shows another cost than the manifest")
    if winner["held_out"]["cost"] == second["cost"]:
        found.append("both models cost the same, so this proves nothing")
    for i, (answer, row) in enumerate(zip(answers, own.itertuples(), strict=True)):
        if (answer["default_probability"], answer["decision"]) != (
            row.score,
            "review" if row.review else "approve",
        ):
            found.append(f"applicant {i}: the API and the exported file decide differently")
    return found


def main() -> None:
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    folder = Path("dist/demo").resolve()
    isolate(folder, Path("params.yaml").resolve())
    from .audit import release_report
    from .config import load_config
    from .release import exported
    from .train import load_split

    print("1. A first model, with all 17 answers, is released.")
    first = release_one()
    before = {p.name: p.read_bytes() for p in Path("model").iterdir()}
    settings = yaml.safe_load(Path("params.yaml").read_text())
    settings["features"]["exclude"].append(HIDDEN)
    Path("params.yaml").write_text(yaml.safe_dump(settings))
    print(f"2. A challenger, without the answer `{HIDDEN}`, tries to replace it.")
    second = release_one()
    manifest = json.loads(Path("manifest.json").read_text())
    print("3. The exported model answers on a local port, and every answer is compared.\n")
    cfg = load_config()
    (_, held_out, _, outcomes), *_ = load_split(cfg)
    release, model = exported("model")
    with redirect_stdout(StringIO()) as audited:
        release_report(cfg, held_out, outcomes, release, model)
    with serving(folder / "model") as url:
        ready = ask(f"{url}/ready")
        answers = [ask(f"{url}/predict", row) for row in held_out[FEATURES].to_dict("records")]
    own = model.decide(held_out)
    found = disagreements(manifest, first, second, audited.getvalue(), ready, answers, own)
    if before != {p.name: p.read_bytes() for p in Path("model").iterdir()}:
        found.append("the refusal changed the exported files")

    loser, winner = manifest["challenger"], manifest["winner"]

    def line(name, *values):
        print(f"{name:<18}{values[0]!s:<36}{values[1]!s}")

    line("", "challenger: REFUSED", "winner: stays released")
    line("training run", loser["run_id"], winner["run_id"])
    line("version", f"v{loser['version']}", f"v{winner['version']}")
    line("held-out cost", *(f"{m['held_out']['cost']:.3f}" for m in (loser, winner)))
    line(
        "bad approved",
        *(f"{m['held_out']['bad_approved']} of {m['held_out']['bad']}" for m in (loser, winner)),
    )
    print(f"\n{manifest['reason']}")
    if found:
        print("\nDISAGREEMENT\n" + "\n".join(found[:10]))
        sys.exit(1)
    total = len(answers)
    print(
        f"Export, manifest, audit and live API name the same winner. {total} of {total} live decisions match."
    )


if __name__ == "__main__":
    main()
