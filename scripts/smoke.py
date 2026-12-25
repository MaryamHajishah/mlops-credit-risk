"""Check a running API from the outside. Standard library only, so CI can run it anywhere.

Usage: python scripts/smoke.py http://localhost:8000 [--manifest dist/manifest.json]

With the manifest, the service must be the winner of the release: the same run, version and threshold.
"""

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

APPLICANT = json.loads(
    (Path(__file__).resolve().parents[1] / "src" / "credit_risk" / "example.json").read_text()
)


def call(base: str, path: str, body: dict | None = None) -> tuple[int, str]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, {"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def wait_until_ready(base: str, seconds: int = 60) -> None:
    for _ in range(seconds):
        try:
            if call(base, "/ready")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit(f"{base} was not ready after {seconds}s")


def wrong(answer: dict) -> list[str]:
    """What is wrong with a response of /predict: a field, its type or range, or the decision itself."""

    def number(key: str) -> bool:
        value = answer.get(key)
        return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)

    numbers = ("default_probability", "threshold")
    if found := [f"{key} is {answer.get(key)!r}" for key in numbers if not number(key)]:
        return found
    score, threshold = answer["default_probability"], answer["threshold"]
    unsupported, reasons = answer.get("unsupported_answers", []), answer.get("reasons")
    if not 0 <= score <= 1 or not 0 < threshold < 1:
        found.append(f"the score {score} or the threshold {threshold} is out of range")
    expected = "review" if score >= threshold or unsupported else "approve"
    if answer.get("decision") != expected:
        found.append(f"decision is {answer.get('decision')!r}, not {expected!r}: {score} against {threshold}")
    if not (isinstance(answer.get("model_version"), str) and answer["model_version"]):
        found.append("model_version is missing")
    try:
        uuid.UUID(answer.get("request_id"))
    except (AttributeError, TypeError, ValueError):
        found.append(f"request_id is {answer.get('request_id')!r}")
    if not isinstance(reasons, list) or len(reasons) > 3:
        found.append("reasons is not a list of at most 3")
    elif [r for r in reasons if set(r) != {"feature", "value", "effect"} or not r["effect"] > 0]:
        found.append("a reason has other fields, or does not raise the risk")
    return found


def expect(name: str, ok: bool, detail: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("url")
    parser.add_argument("--manifest", help="the release manifest that the service has to match")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    wait_until_ready(base)
    ready = json.loads(call(base, "/ready")[1])
    expect("ready", ready.get("status") == "ready", json.dumps(ready))

    status, text = call(base, "/predict", APPLICANT)
    expect("predict", status == 200, text)
    answer = json.loads(text)
    problems = wrong(answer)
    expect("decision", not problems, "; ".join(problems) or f"{answer['decision']} follows from the score")
    served = answer["model_version"], ready.get("model_version")
    expect("one model", served[0] == served[1], f"version {served[0]} decides, version {served[1]} is ready")
    if args.manifest:
        winner = json.loads(Path(args.manifest).read_text())["winner"]
        same = {
            "version": (winner["version"], answer["model_version"], ready.get("model_version")),
            "run": (winner["run_id"], answer.get("model_run_id"), ready.get("model_run_id")),
            "threshold": (winner["threshold"], answer["threshold"]),
        }
        for name, values in same.items():
            expect(f"released {name}", len(set(values)) == 1, " = ".join(map(str, values)))
    for name, change in [
        ("unknown category refused", {"purpose": "banana"}),
        ("out of range refused", {"duration": 0}),
        ("protected attribute refused", {"age": 30}),
    ]:
        status, _ = call(base, "/predict", APPLICANT | change)
        expect(name, status == 422, f"HTTP {status}")
    status, _ = call(base, "/predict", APPLICANT | {"note": "x" * 20_000})
    expect("oversized body refused", status == 413, f"HTTP {status}")
    status, text = call(base, "/metrics")
    expect("metrics", status == 200 and "credit_risk_predictions_total" in text, f"HTTP {status}")


if __name__ == "__main__":
    main()
