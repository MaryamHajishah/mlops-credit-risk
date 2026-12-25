"""Put back faults that version 2.0.0 repaired, one at a time, and check that the tests catch each one.

Usage: python scripts/planted_faults.py    (in the training + dev environment, from a git checkout)

Each fault goes into a copy of the repository, and only the tests that should see it run there. The same
tests must first pass on a copy without a fault. The exit code is 1 if any fault gets through.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = "tests/test_release_contracts.py::"


@dataclass(frozen=True)
class Fault:
    name: str
    file: str
    old: str  # must be in the file exactly once
    new: str
    tests: tuple[str, ...]


FAULTS = [
    Fault(
        "the audit gives the figures of a refused model as those of the released one",
        "src/credit_risk/audit.py",
        "    release_report(cfg, split[1], split[3], release, stored)\n",
        """\
    from dataclasses import replace

    kind, penalty = chosen_model(selection, cfg, sha)
    features = [c for c in COLUMNS if c not in cfg.features.exclude]
    fit = fitter(cfg.model.model_copy(update={"type": kind}), split[0], features, penalty)
    last = replace(stored, pipeline=fit(split[0][features], split[2]), features=features)
    release_report(cfg, split[1], split[3], release, last)
""",
        (CONTRACTS + "test_audit_reports_the_exported_winner_after_rejection",),
    ),
    Fault(
        "a gate passes when a figure is not a number",
        "src/credit_risk/evaluate.py",
        "    if unusable:\n",
        "    if False:\n",
        (CONTRACTS + "test_nan_blocks_the_gate",),
    ),
    Fault(
        "a score below 0 or above 1 leads to a decision",
        "src/credit_risk/scores.py",
        "    if (raw < 0).any() or (raw > 1).any() or not np.allclose(raw.sum(axis=1), 1, atol=1e-6):\n",
        "    if False:\n",
        (CONTRACTS + "test_bad_probability_never_produces_an_action",),
    ),
    Fault(
        "a failed export deletes the earlier one",
        "src/credit_risk/export.py",
        "    dst.parent.mkdir(parents=True, exist_ok=True)\n",
        """\
    import shutil

    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
""",
        (CONTRACTS + "test_failed_download_preserves_the_prior_export",),
    ),
    Fault(
        "a selection file can name a penalty that was never compared",
        "src/credit_risk/train.py",
        "    def one(rows: list[dict], key: str, allowed: list, rule):\n",
        """\
    return choice["chosen"], choice["penalty"]

    def one(rows: list[dict], key: str, allowed: list, rule):
""",
        (CONTRACTS + "test_selection_rejects_penalty_outside_the_grid",),
    ),
    Fault(
        "a chosen gradient boosting stops the audit",
        "src/credit_risk/audit.py",
        "    X, y = df[COLUMNS], (df[TARGET] == POSITIVE).astype(int)\n",
        """\
    if kind != "logistic_regression":
        raise SystemExit(f"this report describes a released logistic regression, and {kind} was chosen")
    X, y = df[COLUMNS], (df[TARGET] == POSITIVE).astype(int)
""",
        ("tests/test_audit.py::test_the_audit_works_for_boosting",),
    ),
    Fault(
        "a chosen gradient boosting stops the check of the results",
        "scripts/check_results.py",
        '        result["Penalty choice"] = None\n',
        "        pass  # an empty table, which no document can show\n",
        ("tests/test_documents.py::test_the_penalty_table_belongs_to_the_logistic_regression",),
    ),
    Fault(
        "smoke.py passes a response without a right decision",
        "scripts/smoke.py",
        "    problems = wrong(answer)\n",
        "    answer.setdefault('decision', None)\n    problems = []\n",
        (CONTRACTS + "test_smoke_checks_the_action",),
    ),
    Fault(
        "traffic.py passes when every request has failed",
        "scripts/traffic.py",
        "    if set(counts) != {200}:\n",
        "    if False:\n",
        (CONTRACTS + "test_traffic_command_reports_failure",),
    ),
    Fault(
        "a deployment leaves the old pods in place, because every image has the same tag",
        "scripts/deploy.py",
        '    reference = f"credit-risk-api:{image_id[7:19]}"\n',
        '    reference = "credit-risk-api:local"\n',
        ("tests/test_scripts.py::test_each_image_gets_its_own_template_and_every_replica_is_checked",),
    ),
]


def copy(folder: Path) -> None:
    """The files that git knows or would add, as they are now. Data, models and the environment stay out."""
    listed = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    names = subprocess.run(listed, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    for name in filter(None, names.split("\0")):
        if (ROOT / name).is_file():  # a deleted file is listed until it is committed
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, folder / name)


def outcome(fault: Fault | None) -> tuple[int, str]:
    """pytest's exit code with this fault, and its last words. Without a fault, all the tests named above."""
    with tempfile.TemporaryDirectory(prefix="planted-") as work:
        folder = Path(work).resolve()
        copy(folder)
        if fault:
            text = (folder / fault.file).read_text()
            if text.count(fault.old) != 1:
                raise ValueError(f"{fault.file} changed, so this fault does not fit any more: {fault.name}")
            (folder / fault.file).write_text(text.replace(fault.old, fault.new))
        tests = fault.tests if fault else sorted({test for f in FAULTS for test in f.tests})
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
            cwd=folder,
            # The copy comes before the installed package. One thread each, because several run at once.
            env=os.environ | {"PYTHONPATH": str(folder / "src"), "OMP_NUM_THREADS": "1", "COLUMNS": "200"},
            capture_output=True,
            text=True,
        )
    failed = re.findall(r"^FAILED \S+?::(.+)$", done.stdout, re.M)
    last = (done.stdout.strip() or done.stderr.strip()).splitlines()[-1]
    return done.returncode, "\n      ".join([last, *failed])


def main(faults: list[Fault] = FAULTS) -> int:
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        (code, clean), *results = pool.map(outcome, [None, *faults])
    if code != 0:
        print(f"The tests fail without any fault, so they cannot show one:\n      {clean}")
        return 1
    print(f"Without a fault: {clean}")
    caught = 0
    for fault, (code, words) in zip(faults, results, strict=True):
        seen = code == 1  # tests ran and failed. Any other code means that they could not run
        caught += seen
        print(f"{'caught    ' if seen else 'NOT CAUGHT'}  {fault.name}\n      {words}")
    print(f"{caught} of {len(faults)} planted faults were caught")
    return 0 if caught == len(faults) else 1


if __name__ == "__main__":
    sys.exit(main())
