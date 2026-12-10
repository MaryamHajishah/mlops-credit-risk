"""Send applicants from the dataset to a running API, optionally with a shift, to exercise drift detection.

Usage: python scripts/traffic.py http://localhost:8000 --rows 400 --shift
"""

import argparse

from smoke import call, wait_until_ready

from credit_risk.data import load
from credit_risk.schema import FEATURES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--shift", action="store_true", help="larger and longer loans than in training")
    parser.add_argument("--data", default="data/credit.csv")
    args = parser.parse_args()

    applicants = load(args.data)[FEATURES].sample(args.rows, random_state=0)
    if args.shift:
        applicants["credit_amount"] = (applicants["credit_amount"] * 1.8).clip(upper=100_000)
        applicants["duration"] = (applicants["duration"] + 12).clip(upper=120)
    wait_until_ready(args.url)
    statuses = [call(args.url, "/predict", row)[0] for row in applicants.to_dict("records")]
    print(f"sent {len(statuses)} applicants, {statuses.count(200)} scored")
