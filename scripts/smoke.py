"""Check a running API from the outside. Standard library only, so CI can run it anywhere.

Usage: python scripts/smoke.py http://localhost:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request

APPLICANT = {
    "duration": 12,
    "amount": 1500,
    "status": "< 0 DM",
    "credit_history": "all credits at this bank paid back duly",
    "purpose": "furniture/equipment",
    "savings": "100 <= x < 500 DM",
    "employment_duration": ">= 7 yrs",
    "installment_rate": "25 <= x < 35",
    "other_debtors": "none",
    "present_residence": ">= 7 yrs",
    "property": "car or other",
    "other_installment_plans": "none",
    "housing": "rent",
    "number_credits": "2-3",
    "job": "skilled employee/official",
    "people_liable": "0 to 2",
    "telephone": "yes (under customer name)",
}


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


def expect(name: str, ok: bool, detail: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    base = sys.argv[1].rstrip("/")
    wait_until_ready(base)
    expect("ready", True, call(base, "/ready")[1])

    status, text = call(base, "/predict", APPLICANT)
    expect("predict", status == 200 and 0 <= json.loads(text)["default_probability"] <= 1, text)
    reasons = json.loads(text)["reasons"]
    expect("reasons", isinstance(reasons, list) and len(reasons) <= 3, f"{len(reasons)} given")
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
