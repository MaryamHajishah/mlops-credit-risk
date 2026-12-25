"""Deploy one or more images to a local kind cluster, one after the other. Standard library only.

Usage: python scripts/deploy.py IMAGE [IMAGE ...]

Each image gets a tag made from its own ID, and that tag goes into the pod template. So another image is
always another template and Kubernetes has to replace the pods, and going back is the same command with the
earlier image. After each step every running replica must have that tag and must serve the model that is
inside the image. `deploy.py A B A` is a roll-out, a second one and a roll back.
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

CLUSTER, NAMESPACE, APP = "credit-risk", "credit-risk", "credit-risk"
TEMPLATE = Path(__file__).resolve().parents[1] / "deploy" / "k8s.yaml"
PLACEHOLDER = "IMAGE_REFERENCE"  # not a valid image, so the template cannot be applied by accident
READY = (
    "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/ready', timeout=5).read().decode())"
)


def call(*command: str, stdin: str | None = None) -> str:
    done = subprocess.run(command, input=stdin, stdout=subprocess.PIPE, text=True)
    if done.returncode:
        sys.exit(f"STOP: `{' '.join(command[:6])}` failed")
    return done.stdout.strip()


def kubectl(*command: str, stdin: str | None = None) -> str:
    return call("kubectl", "--context", f"kind-{CLUSTER}", "--namespace", NAMESPACE, *command, stdin=stdin)


def inside(image: str) -> tuple[str, str]:
    """An immutable name for the image, and the run of the model inside it."""
    image_id = call("docker", "image", "inspect", "--format", "{{.Id}}", image)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        sys.exit(f"STOP: {image} has no usable ID: {image_id}")
    reference = f"credit-risk-api:{image_id[7:19]}"
    call("docker", "tag", image, reference)
    release = call("docker", "run", "--rm", "--entrypoint", "cat", reference, "/app/model/release.json")
    return reference, json.loads(release)["run_id"]


def manifest(reference: str) -> str:
    text = TEMPLATE.read_text()
    if text.count(PLACEHOLDER) != 1:
        sys.exit(f"STOP: {TEMPLATE.name} must have exactly one {PLACEHOLDER}")
    return text.replace(PLACEHOLDER, reference)


def replicas() -> tuple[int, list[dict]]:
    """How many are wanted, and the image and the served model of each one that is not on its way out."""
    wanted = json.loads(kubectl("get", "deployment", APP, "--output", "json"))["spec"]["replicas"]
    pods = json.loads(kubectl("get", "pods", "--selector", f"app={APP}", "--output", "json"))["items"]
    found = []
    for pod in pods:
        if "deletionTimestamp" not in pod["metadata"]:
            name = pod["metadata"]["name"]
            served = json.loads(kubectl("exec", name, "--", "python", "-c", READY))
            image = pod["spec"]["containers"][0]["image"]
            found.append({"pod": name, "image": image, "run": served["model_run_id"]})
    return wanted, found


def deploy(image: str) -> str:
    reference, run = inside(image)
    call("kind", "load", "docker-image", reference, "--name", CLUSTER)
    kubectl("apply", "--filename", "-", stdin=manifest(reference))
    kubectl("rollout", "status", f"deployment/{APP}", "--timeout", "180s")
    for _ in range(30):  # a replaced pod can take a moment to leave
        wanted, found = replicas()
        if len(found) == wanted:
            break
        time.sleep(2)
    wrong = [pod for pod in found if (pod["image"], pod["run"]) != (reference, run)]
    if len(found) != wanted or wrong:
        sys.exit(f"STOP: {wanted} replicas of {reference} with run {run} are wanted, and there are {found}")
    for pod in found:
        print(f"ok    {pod['pod']}: image {pod['image']}, model run {pod['run']}", flush=True)
    return run


def main(images: list[str]) -> None:
    if not images:
        sys.exit(__doc__)
    if CLUSTER not in call("kind", "get", "clusters").split():
        call("kind", "create", "cluster", "--name", CLUSTER, "--wait", "120s")
    runs = []
    for image in images:
        print(f"deploying {image}", flush=True)
        runs.append(deploy(image))
    if len(set(images)) > 1 and len(set(runs)) != len(set(images)):
        sys.exit("STOP: two of the images have the same model, so the change between them shows nothing")


if __name__ == "__main__":
    main(sys.argv[1:])
