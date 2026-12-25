"""The tables of RESULTS.md that a run can produce. Standard library only.

Usage: python scripts/check_results.py             fail if RESULTS.md differs from this run
       python scripts/check_results.py --write     put the tables of this run into RESULTS.md
       python scripts/check_results.py --summary   print the release and the same tables, for the CI summary

Headers, precision and rows are defined here and not read from the document. A cell is right only if it is
the text that this file would write, so `1` is not 0.670 and a swapped header is not a detail.

The section "Released models" is a record of past releases. It is compared only with the model that is
released now, and a run never has to rewrite it: the outcome of the current comparison is in the manifest.
"""

import argparse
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
RELEASED = "Released models"
RELEASED_HEADER = ["Version", "Run", "Files", "Held-out cost", "Sent to review", "Bad approved"]
NOT_APPLICABLE = "Not applicable"


def number(value, digits: int = 3) -> str:
    return "too small" if value is None else f"{value:.{digits}f}"


def share(value: float) -> str:
    """1.00 would say that every resample counted."""
    return ">0.99" if 0.995 <= value < 1 else f"{value:.2f}"


def recipe_name(run: dict) -> str:
    return NAMES[run["model"]] + ("" if run["penalty"] is None else f", penalty {run['penalty']:g}")


def tables(choice: dict, run: dict) -> dict[str, tuple[list[str], list[list[str]]]]:
    """Heading: header and rows. None instead of a table means that the section does not apply."""

    def costs(row):
        return [number(row[k]) for k in ("cost", "difference", "standard_error")]

    def chosen(row):
        return "yes" if row["chosen"] else ""

    def group(g):
        return GROUPS[g["attribute"]] + g["group"]

    development = run["development"]
    flagged = "\n".join(development["calibration_warnings"])
    result = {
        "Model choice": (
            ["Candidate", "Cost", "Difference", "Standard error", "Chosen"],
            [[NAMES[c["candidate"]], *costs(c), chosen(c)] for c in choice["candidates"]],
        ),
        "Penalty choice": (
            [
                *("Penalty", "Cost", "Difference", "Standard error", "ROC AUC"),
                *("Ratio by age", "Ratio among good", "Chosen"),
            ],
            [
                [
                    f"{p['penalty']:g}",
                    *costs(p),
                    *(number(p[k]) for k in ("roc_auc", "ratio", "ratio_if_good")),
                ]
                + [chosen(p)]
                for p in choice["penalties"]
            ],
        ),
        "Challenger on the held-out rows": (
            ["Recipe", "ROC AUC", "Brier skill", "Cost", "Sent to review", "Bad approved"],
            [
                [recipe_name(run), *(number(run[k]) for k in ("roc_auc", "brier_skill", "cost"))]
                + [f"{run['reviewed']} of {run['rows']}", f"{run['bad_approved']} of {run['bad']}"]
            ],
        ),
        "Saving over no model": (
            ["Rows", "Saving", "Low", "High", "Resamples with a saving"],
            [
                [SAVINGS[rows], *(number(s[k]) for k in ("saving", "low", "high")), share(s["confidence"])]
                for rows, s in run["saving_over_no_model"].items()
            ],
        ),
        "Decisions by group": (
            ["Group", "Size", "Approved", "Ratio", "Good", "Good approved", "Ratio among good", "Bad"]
            + ["Bad approved"],
            [
                [group(g), str(g["n"]), number(g["approval_rate"]), number(g["ratio"])]
                + [str(g["n_good"]), number(g["approval_rate_if_good"]), number(g["ratio_if_good"])]
                + [str(g["n_bad"]), number(g["approval_rate_if_bad"])]
                for g in development["fairness"]
            ],
        ),
        "Calibration by group": (
            ["Group", "Size", "Predicted", "Observed", "Standard errors", "Warning"],
            [
                [group(g), str(g["n"]), number(g["predicted_risk"]), number(g["bad_rate"])]
                + [number(g["standard_errors"], 2)]
                + ["yes" if f"{g['attribute']} {g['group']}: observed" in flagged else ""]
                for g in development["fairness"]
            ],
        ),
    }
    if choice["chosen"] != "logistic_regression":
        if choice["penalties"]:
            raise ValueError(f"a penalty search for {choice['chosen']}")
        result["Penalty choice"] = None
    elif not choice["penalties"]:
        raise ValueError("a logistic regression was chosen, and the selection has no penalty rows")
    return result


def released_row(manifest: dict) -> list[str]:
    winner = manifest["winner"]
    held_out = winner["held_out"]
    return [
        *(f"v{winner['version']}", f"`{winner['run_id']}`", f"`{winner['artifact_sha256'][:16]}`"),
        *(number(held_out["cost"]), f"{held_out['reviewed']} of {held_out['rows']}"),
        f"{held_out['bad_approved']} of {held_out['bad']}",
    ]


def section(text: str, heading: str) -> tuple[int, int]:
    start = f"\n{text}".find(f"\n## {heading}")
    if start < 0:
        raise ValueError(f"RESULTS.md has no section '{heading}'")
    end = text.find("\n## ", start + 1)
    return start, len(text) if end < 0 else end


def table_in(text: str, heading: str) -> tuple[int, int]:
    """Where the first table under a heading starts and ends."""
    first, last = section(text, heading)
    start = text.find("\n|", first, last)
    if start < 0:
        raise ValueError(f"RESULTS.md has no table under '{heading}'")
    end = text.find("\n\n", start)
    return start + 1, last if end < 0 else min(end, last)


def shown(text: str, heading: str) -> tuple[list[str], list[list[str]]]:
    start, end = table_in(text, heading)
    rows = [[cell.strip() for cell in line.strip()[1:-1].split("|")] for line in text[start:end].splitlines()]
    if len(rows) < 3:
        raise ValueError(f"RESULTS.md has a table without rows under '{heading}'")
    return rows[0], rows[2:]


def compare(heading: str, header: list, rows: list, found_header: list, found_rows: list) -> list[str]:
    if found_header != header:
        return [f"{heading}: the header is {found_header}, and has to be {header}"]
    problems = []
    wanted, there = {row[0]: row for row in rows}, {row[0]: row for row in found_rows}
    if len(there) != len(found_rows):
        problems.append(f"{heading}: a row is there twice")
    problems += [f"{heading}: '{name}' is not in RESULTS.md" for name in wanted if name not in there]
    problems += [f"{heading}: '{name}' is only in RESULTS.md" for name in there if name not in wanted]
    for name in wanted.keys() & there.keys():
        if len(there[name]) != len(header):
            problems.append(f"{heading}: '{name}' has {len(there[name])} cells, not {len(header)}")
            continue
        for column, cell, value in zip(header, there[name], wanted[name], strict=True):
            if cell != value:
                problems.append(f"{heading}: '{name}', {column}: {cell!r} there, {value!r} here")
    return problems


def problems(text: str, choice: dict, runs: list[dict], manifest: dict | None = None) -> list[str]:
    if not runs:
        return ["the pipeline produced no run"]
    found = []
    for heading, expected in tables(choice, runs[-1]).items():
        if expected is None:
            first, last = section(text, heading)
            if NOT_APPLICABLE not in text[first:last] or "\n|" in text[first:last]:
                found.append(f"{heading}: RESULTS.md must say that it does not apply to {choice['chosen']}")
            continue
        found += compare(heading, *expected, *shown(text, heading))
    if manifest:
        header, rows = shown(text, RELEASED)
        now, same = released_row(manifest), [r for r in rows if r[0] == f"v{manifest['winner']['version']}"]
        if header != RELEASED_HEADER:
            found.append(f"{RELEASED}: the header is {header}, and has to be {RELEASED_HEADER}")
        elif same:
            found += compare(RELEASED, header, [now], header, same)
        elif [r for r in rows if r[1] == now[1]]:
            found.append(f"{RELEASED}: run {now[1]} is listed under another version than {now[0]}")
    return found


def notes(text: str, manifest: dict) -> list[str]:
    version = f"v{manifest['winner']['version']}"
    if version in [row[0] for row in shown(text, RELEASED)[1]]:
        return []
    return [f"{RELEASED} has no row for {version} yet. Add it with the release that ships it"]


def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("|" + "|".join(f" {c} " if c != "---" else c for c in line) + "|" for line in lines)


def write(text: str, choice: dict, run: dict) -> str:
    for heading, expected in tables(choice, run).items():
        if expected is not None:
            start, end = table_in(text, heading)
            text = text[:start] + markdown(*expected) + text[end:]
    return text


def summary(choice: dict, runs: list[dict], manifest: dict) -> str:
    """The current comparison, from the manifest, and then the figures of the challenger's recipe."""
    models = {k: manifest[k] for k in ("incumbent", "challenger", "winner") if manifest[k]}

    def counts(part: str, whole: str) -> list[str]:
        return [f"{m['held_out'][part]} of {m['held_out'][whole]}" for m in models.values()]

    rows = [
        ["version", *(f"v{m['version']}" if m["version"] else "not registered" for m in models.values())],
        ["training run", *(f"`{m['run_id']}`" for m in models.values())],
        ["files", *(f"`{m['artifact_sha256'][:16]}`" for m in models.values())],
        ["threshold", *(repr(m["threshold"]) for m in models.values())],
        ["held-out cost", *(number(m["held_out"]["cost"]) for m in models.values())],
        ["sent to review", *counts("reviewed", "rows")],
        ["bad approved", *counts("bad_approved", "bad")],
    ]
    winner = manifest["winner"]
    parts = [
        f"## Release: {manifest['outcome']}\n\n{manifest['reason']}",
        markdown(["", *models], rows),
        "`winner` is the exported model file, opened and scored again. Its out-of-fold figures: "
        + ("in the manifest" if isinstance(winner["development"], dict) else winner["development"]),
        f"## The recipe of the challenger\n\nThese figures describe {recipe_name(runs[-1])}, run "
        f"`{runs[-1]['run_id']}`. They are not claimed for the winner.",
    ]
    for heading, expected in tables(choice, runs[-1]).items():
        parts.append(f"### {heading}\n\n" + (markdown(*expected) if expected else f"{NOT_APPLICABLE}."))
    development = runs[-1]["development"]
    parts += [
        f"**Warning:** {warning}"
        for warning in development["fairness_warnings"] + development["calibration_warnings"]
    ]
    return "\n\n".join(parts) + "\n"


def main(
    results="RESULTS.md",
    selection="dist/selection.json",
    runs="dist/runs.jsonl",
    manifest="dist/manifest.json",
    action="check",
) -> None:
    choice = json.loads(Path(selection).read_text())
    lines = [json.loads(line) for line in Path(runs).read_text().splitlines()]
    release = json.loads(Path(manifest).read_text())
    if action == "summary":
        print(summary(choice, lines, release))
        return
    text = Path(results).read_text()
    if action == "write":
        Path(results).write_text(write(text, choice, lines[-1]))
        print(f"wrote the tables of run {lines[-1]['run_id']} into {results}")
        return
    if found := problems(text, choice, lines, release):
        sys.exit("RESULTS.md does not match this run\n" + "\n".join(found))
    for heading, expected in tables(choice, lines[-1]).items():
        print(f"ok    {heading}: " + (f"{len(expected[1])} rows" if expected else NOT_APPLICABLE.lower()))
    matches = f"v{release['winner']['version']} matches"
    print(f"ok    {RELEASED}: " + ("; ".join(notes(text, release)) or matches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="RESULTS.md")
    parser.add_argument("--selection", default="dist/selection.json")
    parser.add_argument("--runs", default="dist/runs.jsonl")
    parser.add_argument("--manifest", default="dist/manifest.json")
    parser.add_argument("--write", dest="action", action="store_const", const="write", default="check")
    parser.add_argument("--summary", dest="action", action="store_const", const="summary")
    main(**vars(parser.parse_args()))
