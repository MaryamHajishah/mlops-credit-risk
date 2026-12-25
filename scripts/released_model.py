"""Fetch the model of the published image, and check what the next image will contain. Standard library only.

Usage: python scripts/released_model.py fetch OWNER/REPO FOLDER
       python scripts/released_model.py check FOLDER    (after `make pipeline export`)

`fetch` needs docker and gh. It stops at the first problem and then leaves no folder behind, so that nothing
later in the run can mistake a failure for "there is no released model yet".
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

WORKFLOW = ".github/workflows/ci.yml"
REF = "refs/heads/main"


def call(*command: str) -> str:
    """Standard output of a command. Its error output stays visible in the log."""
    try:
        return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"STOP, the released model is not available: {exc}")


def fetch(repository: str, folder: Path) -> None:
    if folder.exists():
        sys.exit(f"STOP: {folder} exists already")
    image = f"ghcr.io/{repository.lower()}"
    manifest = call(
        "docker", "buildx", "imagetools", "inspect", f"{image}:latest", "--format", "{{json .Manifest}}"
    )
    found = re.search(r'"digest":\s*"(sha256:[0-9a-f]{64})"', manifest)
    if not found:
        sys.exit(f"STOP: the registry gave no digest for {image}:latest: {manifest!r}")
    pinned = f"{image}@{found[1]}"  # from here on the digest is used, because the tag can move
    print(f"released image: {pinned}", flush=True)
    call(
        *("gh", "attestation", "verify", f"oci://{pinned}", "--repo", repository),
        *("--signer-workflow", f"{repository}/{WORKFLOW}", "--source-ref", REF),
        *("--predicate-type", "https://slsa.dev/provenance/v1", "--deny-self-hosted-runners"),
    )
    print(f"signature: provenance verified for {repository}, {WORKFLOW}, {REF}", flush=True)
    call("docker", "pull", "--quiet", pinned)
    container = call("docker", "create", pinned)  # created and never started
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        call("docker", "cp", f"{container}:/app/model", str(folder))
        if not (folder / "release.json").is_file():
            sys.exit("STOP: the released image has no /app/model/release.json")
    except SystemExit:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        call("docker", "rm", container)
    print(f"released model: {json.loads((folder / 'release.json').read_text())}")


def files(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def check(released: Path, exported: Path = Path("dist/model"), runs: Path = Path("dist/runs.jsonl")) -> None:
    """A refused challenger leaves the released files as they are. A promoted one has another version."""
    before, after = files(released), files(exported)
    old, new = (json.loads(f["release.json"]) for f in (before, after))
    last = json.loads(runs.read_text().splitlines()[-1])
    print(f"decision: {last['reason']}")
    if not last["promoted"]:
        changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
        if changed:
            sys.exit(f"STOP: the challenger was refused, but these files changed: {changed}")
        print(f"the image keeps the released model, version {new['version']}: {len(after)} files, same bytes")
    elif (new["name"], new["version"]) == (old["name"], old["version"]) or new["run_id"] != last["run_id"]:
        sys.exit(f"STOP: a new model was promoted, but the export says {new} and the released one was {old}")
    else:
        print(f"the image gets a new model: {new['name']} version {new['version']}, before {old['version']}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["fetch", repository, folder]:
            fetch(repository, Path(folder))
        case ["check", folder]:
            check(Path(folder))
        case _:
            sys.exit(__doc__)
