"""E5: drives the ramp against a Kubernetes deployment and records replicas and HPA state while it runs.

    uv run python -m bench.k8s_ramp --host http://127.0.0.1:PORT

Use `minikube service --url inference-server` rather than `kubectl port-forward`, which is a bottleneck and
pins every request to one pod.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def kubectl(*args: str) -> str:
    return subprocess.run(["kubectl", *args], capture_output=True, text=True, check=True).stdout.strip()


def record(path: Path, stop: threading.Event) -> None:
    fields = "{.spec.replicas},{.status.readyReplicas}"
    cpu = "{.status.currentMetrics[0].resource.current.averageUtilization}"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "desired_replicas", "ready_replicas", "cpu_utilization_percent"])
        while not stop.is_set():
            try:
                deploy = kubectl("get", "deploy", "inference-server", "-o", f"jsonpath={fields}").split(",")
                hpa = kubectl("get", "hpa", "inference-server", "-o", f"jsonpath={cpu}")
            except subprocess.CalledProcessError as exc:  # the API server can be slow under load; leave a gap
                print(f"kubectl failed: {exc.stderr}", file=sys.stderr)
            else:
                writer.writerow([int(time.time()), *deploy, hpa])
                f.flush()
            stop.wait(5)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    host = parser.parse_args().host
    out = ROOT / "results" / f"{date.today().isoformat()}-E5-hpa"
    out.mkdir(parents=True)
    stop = threading.Event()
    recorder = threading.Thread(target=record, args=(out / "replicas.csv", stop))
    recorder.start()
    try:
        subprocess.run(
            [
                sys.executable, "-m", "locust", "-f", str(ROOT / "load_tests/locustfile.py"), "--headless",
                "--host", host, "--processes", "-1", "--exit-code-on-error", "0", "--only-summary",
                "--csv", str(out / "locust"), "--csv-full-history",
            ],
            check=True,
            env=os.environ | {"LOCUST_SHAPE": "ramp"},
        )  # fmt: skip
        stop.wait(180)  # also record the start of scale-down
    finally:
        stop.set()
        recorder.join()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    config = {
        "git_sha": sha.stdout.strip(),
        "host": host,
        "kubernetes": json.loads(kubectl("version", "-o", "json"))["serverVersion"]["gitVersion"],
        "deployment": json.loads(kubectl("get", "deploy", "inference-server", "-o", "json"))["spec"],
        "hpa": json.loads(kubectl("get", "hpa", "inference-server", "-o", "json"))["spec"],
        "client_shares_machine_with_cluster": True,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
