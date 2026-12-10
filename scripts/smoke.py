"""Check a running API from the outside. Standard library only, so CI can run it anywhere.

Usage: python scripts/smoke.py http://localhost:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request

APPLICANT = {
    "duration": 6,
    "credit_amount": 1169,
    "installment_commitment": 4,
    "residence_since": 4,
    "existing_credits": 2,
    "num_dependents": 1,
    "checking_status": "<0",
    "credit_history": "critical/other existing credit",
    "purpose": "radio/tv",
    "savings_status": "no known savings",
    "employment": ">=7",
    "other_parties": "none",
    "property_magnitude": "real estate",
    "other_payment_plans": "none",
    "housing": "own",
    "job": "skilled",
    "own_telephone": "yes",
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
    status, text = call(base, "/metrics")
    expect("metrics", status == 200 and "credit_risk_predictions_total" in text, f"HTTP {status}")
