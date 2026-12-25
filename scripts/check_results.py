"""Compare the tables in RESULTS.md with what the pipeline has just produced. Standard library only.

Every number is compared to the decimals shown. A missing table, row or cell is a failure, not a pass.

Usage: python scripts/check_results.py    (in CI, after the released model was restored as the champion and
`make pipeline` ran. A first local run has no champion, so its outcome differs)
"""

import json
import sys
from pathlib import Path

NAMES = {
    "baseline": "Baseline (base rate)",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
}
SAVINGS = {"training": "Training rows, out of fold", "held_out": "Held-out rows"}
GROUPS = {"age": "Age ", "foreign_worker": "Foreign worker: ", "personal_status": "Personal status: "}


def table(text: str, heading: str) -> dict[str, list[str]]:
    """The first table under a heading: its first column, and the other cells of that row."""
    if f"\n## {heading}" not in text:
        raise ValueError(f"RESULTS.md has no section '{heading}'")
    section = text.split(f"\n## {heading}", 1)[1].split("\n## ", 1)[0]
    lines = section[section.find("\n|") + 1 :].split("\n\n", 1)[0].splitlines()
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines[2:]]
    found = {row[0]: row[1:] for row in rows}
    if not rows or len(found) != len(rows):
        raise ValueError(f"RESULTS.md has no table, or a row twice, under '{heading}'")
    return found


def expected(choice: dict, runs: list[dict]) -> dict[str, dict[str, list]]:
    """Heading: row: cells. A number is compared as a number, and None stands for "too small"."""

    def cells(row, *keys):
        return [row[k] for k in keys]

    def chosen(row):
        return "yes" if row["chosen"] else ""

    costs = ("cost", "difference", "standard_error")
    tables = {
        "Model choice": {NAMES[c["candidate"]]: [*cells(c, *costs), chosen(c)] for c in choice["candidates"]},
        "Penalty choice": {
            f"{p['penalty']:g}": [*cells(p, *costs, "roc_auc", "ratio", "ratio_if_good"), chosen(p)]
            for p in choice["penalties"]
        },
        "Release": {},
        "Evidence for the cost gate": {},
        "Approval and calibration by group": {},
        "Calibration warnings": {},
    }
    for run in runs:
        penalty = "" if run["penalty"] is None else f", penalty {run['penalty']:g}"
        state = (
            "registered, promoted" if run["promoted"] else "registered" if run["registered"] else "rejected"
        )
        outcome = f"{state}: {run['reason']}"
        row = [*cells(run, "roc_auc", "brier_skill", "cost"), outcome]
        tables["Release"][NAMES[run["model"]] + penalty] = row
        for rows, saving in run["saving_over_no_model"].items():
            tables["Evidence for the cost gate"][SAVINGS[rows]] = cells(
                saving, "saving", "low", "high", "confidence"
            )
        for g in run["fairness"]:
            keys = ("n", "approval_rate", "ratio", "n_good", "approval_rate_if_good", "ratio_if_good")
            row = cells(g, *keys, "predicted_risk", "bad_rate")
            name = GROUPS[g["attribute"]] + g["group"]
            tables["Approval and calibration by group"][name] = row
            flagged = f"{g['attribute']} {g['group']}: observed" in "\n".join(run["calibration_warnings"])
            row = [*cells(g, "n", "predicted_risk", "bad_rate", "standard_errors"), "yes" if flagged else ""]
            tables["Calibration warnings"][name] = row
    return tables


def same(shown: str, value) -> bool:
    if value is None:
        return shown == "too small"
    if isinstance(value, str):
        return shown == value
    return shown == f"{value:.{len(shown.partition('.')[2])}f}"


def problems(text: str, choice: dict, runs: list[dict]) -> list[str]:
    found = []
    for heading, rows in expected(choice, runs).items():
        if not rows:
            found.append(f"{heading}: the pipeline produced no rows")
            continue
        shown = table(text, heading)
        found += [f"{heading}: '{name}' is not in RESULTS.md" for name in rows if name not in shown]
        found += [f"{heading}: '{name}' is only in RESULTS.md" for name in shown if name not in rows]
        for name in rows.keys() & shown.keys():
            if len(shown[name]) != len(rows[name]):
                found.append(f"{heading}: '{name}' has {len(shown[name])} cells, not {len(rows[name])}")
                continue
            for column, (cell, value) in enumerate(zip(shown[name], rows[name], strict=True), start=2):
                if not same(cell, value):
                    found.append(f"{heading}: '{name}', column {column}: {cell!r} there, {value!r} here")
    return found


def main(results="RESULTS.md", selection="dist/selection.json", runs="dist/runs.jsonl") -> None:
    choice = json.loads(Path(selection).read_text())
    lines = [json.loads(line) for line in Path(runs).read_text().splitlines()]
    if found := problems(Path(results).read_text(), choice, lines):
        sys.exit("RESULTS.md does not match this run\n" + "\n".join(found))
    for heading, rows in expected(choice, lines).items():
        print(f"ok    {heading}: {len(rows)} rows, {sum(map(len, rows.values()))} cells")


if __name__ == "__main__":
    main()
