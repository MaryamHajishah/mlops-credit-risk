"""Watch a weaker model lose and a better one win, and check each time that everybody names the same winner.

    make demo

Three models are trained on made-up applicants in dist/demo, with their own registry. The first one is held
back by a strong regularisation. The second one does not get an answer that matters: it passes every fixed
check, and is refused because the first one is cheaper. The third one is not held back, and is accepted.
After each comparison the exported file, the release manifest, the audit and a live API have to name the same
winner, and every live decision has to be that of the file. The exit code is 1 if anything disagrees.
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
HELD_BACK, FREE = 0.1, 1.0  # C of the logistic regression: a small one keeps every score near the average
BETTER = "better"  # folder of the accepted release. The files of the refusal stay beside it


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
    settings["model"]["logistic_regression"]["C"] = HELD_BACK
    Path("params.yaml").write_text(yaml.safe_dump(settings))


def change(exclude: list[str], c: float) -> None:
    settings = yaml.safe_load(Path("params.yaml").read_text())
    settings["features"]["exclude"] = exclude
    settings["model"]["logistic_regression"]["C"] = c
    Path("params.yaml").write_text(yaml.safe_dump(settings))


def release_one(folder: str = ".") -> dict:
    """The steps of `make pipeline export`, with the files in this folder."""
    from . import release, select, train
    from .export import export

    out = Path(folder)
    select.run(out=out / "selection.json")
    result = train.run(selection=out / "selection.json")
    (out / "runs.jsonl").write_text(json.dumps(result) + "\n")
    export(dst=out / "model")
    release.write_manifest(out / "model", out / "runs.jsonl", "params.yaml", out / "manifest.json")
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


def disagreements(
    manifest: dict, first: dict, second: dict, audited: str, ready, answers, own, accepted: bool = False
) -> list[str]:
    """Every way in which the export, the manifest, the audit and the live API could mean another model than
    the right one: the second if it has to be accepted, and else the first."""
    winner, found = manifest["winner"], []
    right, loser = (second, first) if accepted else (first, second)
    if accepted and not (second["promoted"] and manifest["outcome"] == "promoted"):
        found.append(f"the better model was not accepted: {second['reason']}")
    if not accepted and (second["promoted"] or manifest["outcome"] != "refused"):
        found.append(f"the weaker model was not refused: {second['reason']}")
    names = {
        "the manifest": winner["run_id"],
        "the audit": re.search(r"^RELEASED MODEL: .* of run (\S+)", audited, re.M)[1],
        "/ready": ready["model_run_id"],
        **{f"answer {i}": a["model_run_id"] for i, a in enumerate(answers)},
    }
    found += [f"{who} names run {run}" for who, run in names.items() if run != right["run_id"]]
    if f"{winner['held_out']['cost']:.3f}" not in audited:
        found.append("the audit shows another cost than the manifest")
    if winner["held_out"]["cost"] == loser["cost"]:
        found.append("both models cost the same, so this proves nothing")
    for i, (answer, row) in enumerate(zip(answers, own.itertuples(), strict=True)):
        if (answer["default_probability"], answer["decision"]) != (
            row.score,
            "review" if row.review else "approve",
        ):
            found.append(f"applicant {i}: the API and the exported file decide differently")
    return found


def compare(folder: Path, first: dict, second: dict, accepted: bool) -> tuple[dict, list[str], int]:
    """Ask everybody about the release in this folder: its manifest, what disagrees, and how many live
    decisions were compared."""
    from .audit import release_report
    from .config import load_config
    from .release import exported
    from .train import load_split

    manifest, cfg = json.loads((folder / "manifest.json").read_text()), load_config()
    (_, held_out, _, outcomes), *_ = load_split(cfg)
    release, model = exported(folder / "model")
    with redirect_stdout(StringIO()) as audited:
        release_report(cfg, held_out, outcomes, release, model)
    with serving(folder / "model") as url:
        ready = ask(f"{url}/ready")
        answers = [ask(f"{url}/predict", row) for row in held_out[FEATURES].to_dict("records")]
    own = model.decide(held_out)
    found = disagreements(manifest, first, second, audited.getvalue(), ready, answers, own, accepted)
    return manifest, found, len(answers)


def show(manifest: dict, found: list[str], total: int) -> None:
    """Both models side by side, and the exit if anything disagrees."""
    if manifest["outcome"] == "promoted":
        left, right = (
            ("before: REPLACED", manifest["incumbent"]),
            ("challenger: ACCEPTED", manifest["winner"]),
        )
    else:
        left = "challenger: " + manifest["outcome"].upper(), manifest["challenger"]
        right = "winner: stays released", manifest["winner"]

    def line(name, *values):
        print(f"   {name:<18}{values[0]!s:<36}{values[1]!s}")

    models = left[1], right[1]
    line("", left[0], right[0])
    line("training run", *(m["run_id"] for m in models))
    line("version", *(f"v{m['version']}" for m in models))
    line("held-out cost", *(f"{m['held_out']['cost']:.3f}" for m in models))
    line("bad approved", *(f"{m['held_out']['bad_approved']} of {m['held_out']['bad']}" for m in models))
    print(f"\n   {manifest['reason']}")
    if found:
        print("\nDISAGREEMENT\n" + "\n".join(found[:10]))
        sys.exit(1)
    print(
        "   Export, manifest, audit and live API name the same winner. "
        f"{total} of {total} live decisions match.\n"
    )


def main() -> None:
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    folder = Path("dist/demo").resolve()
    isolate(folder, Path("params.yaml").resolve())

    def files() -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in Path("model").iterdir()}

    print("1. A first model is released. A setting holds it back.")
    first, before = release_one(), files()
    print(f"2. A challenger, without the answer `{HIDDEN}`, tries to replace it.")
    change([*PROTECTED, HIDDEN], HELD_BACK)
    second = release_one()
    manifest, found, total = compare(folder, first, second, accepted=False)
    if before != files():
        found.append("the refusal changed the exported files")
    show(manifest, found, total)
    print("3. Another challenger, with every answer and not held back, tries the same.")
    change(list(PROTECTED), FREE)
    third = release_one(BETTER)
    show(*compare(folder / BETTER, first, third, accepted=True))


if __name__ == "__main__":
    main()
