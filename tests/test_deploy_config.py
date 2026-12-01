"""Checks that the deployment files agree with each other and with the code. No cluster needed."""

from pathlib import Path
from typing import Any

import yaml

from app.config import Settings

ROOT = Path(__file__).parent.parent


def k8s(name: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / "k8s" / f"{name}.yaml").read_text())  # type: ignore[no-any-return]


def test_configmap_is_accepted_by_settings() -> None:
    data = k8s("configmap")["data"]
    not_ours = {"OMP_NUM_THREADS"}
    fields = set(Settings.model_fields)
    assert {key.lower() for key in data.keys() - not_ours} <= fields  # unknown names are silently ignored
    values: dict[str, Any] = {key.lower(): value for key, value in data.items()}
    Settings(_env_file=None, model_v1_id="org/v1", **values)


def test_grace_period_covers_the_whole_shutdown() -> None:
    pod = k8s("deployment")["spec"]["template"]["spec"]
    pre_stop = int(pod["containers"][0]["lifecycle"]["preStop"]["exec"]["command"][1])
    data = k8s("configmap")["data"]
    dockerfile = (ROOT / "Dockerfile").read_text()
    uvicorn = int(dockerfile.split('"--timeout-graceful-shutdown", "')[1].split('"')[0])
    total = pre_stop + uvicorn + int(data["DRAIN_TIMEOUT_S"]) + int(data["SHUTDOWN_DELAY_S"])
    assert pod["terminationGracePeriodSeconds"] > total
    # Accepted requests must be able to finish before uvicorn cancels them.
    assert uvicorn * 1000 > int(data["REQUEST_TIMEOUT_MS"])


def test_probes_and_rollout() -> None:
    spec = k8s("deployment")["spec"]
    container = spec["template"]["spec"]["containers"][0]
    assert container["startupProbe"]["httpGet"]["path"] == "/ready"
    assert container["readinessProbe"]["httpGet"]["path"] == "/ready"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"
    assert spec["strategy"]["rollingUpdate"]["maxUnavailable"] == 0


def test_selectors_and_names_match() -> None:
    labels = k8s("deployment")["spec"]["template"]["metadata"]["labels"]
    assert k8s("service")["spec"]["selector"].items() <= labels.items()
    target = k8s("hpa")["spec"]["scaleTargetRef"]
    assert (target["kind"], target["name"]) == ("Deployment", k8s("deployment")["metadata"]["name"])
