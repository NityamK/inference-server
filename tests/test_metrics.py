import asyncio
import json
import math
import re
import threading
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from httpx import AsyncClient

from app.metrics.gpu import poll_gpu
from app.metrics.metrics import Metrics
from app.models.types import GpuInfo
from tests.fakes import FakePredictor


def value(app: FastAPI, name: str, **labels: str) -> float | None:
    return app.state.inference.metrics.registry.get_sample_value(name, labels)


async def test_successful_request_is_measured_end_to_end_and_split(client: AsyncClient, app: FastAPI) -> None:
    await client.post("/batch-predict", json={"texts": ["a", "b", "c"]})
    assert value(app, "inference_requests_total", version="v1", status="200") == 1
    assert value(app, "inference_request_duration_seconds_count", version="v1") == 1
    assert value(app, "inference_queue_wait_seconds_count", version="v1") == 3  # per item
    assert value(app, "inference_compute_seconds_count", version="v1") == 1  # per batch
    assert value(app, "inference_batch_size_sum", version="v1") == 3
    assert value(app, "inference_active_requests") == 0


async def test_waiting_behind_a_busy_worker_counts_as_queue_wait(
    client: AsyncClient, app: FastAPI, fake: FakePredictor
) -> None:
    fake.gate = threading.Event()
    first = asyncio.create_task(client.post("/predict", json={"text": "first"}))
    assert await asyncio.to_thread(fake.started.wait, 5)
    second = asyncio.create_task(client.post("/predict", json={"text": "second"}))
    await asyncio.sleep(0.1)
    assert value(app, "inference_queue_depth", version="v1") == 1
    assert value(app, "inference_active_requests") == 2
    fake.gate.set()
    await asyncio.gather(first, second)
    wait = value(app, "inference_queue_wait_seconds_sum", version="v1")
    assert wait is not None and wait >= 0.1
    assert value(app, "inference_queue_depth", version="v1") == 0


async def test_failures_are_counted_by_status_and_reason(
    client: AsyncClient, app: FastAPI, fake: FakePredictor
) -> None:
    processor = app.state.inference.registry.resolve("v1").processor

    fake.error = RuntimeError("boom")
    await client.post("/predict", json={"text": "x"})
    fake.error = None
    assert value(app, "inference_requests_total", version="v1", status="500") == 1

    processor._max_queue_size = 0
    await client.post("/predict", json={"text": "x"})
    processor._max_queue_size = 100
    assert value(app, "inference_requests_total", version="v1", status="503") == 1
    assert value(app, "inference_rejected_total", version="v1", reason="queue_full") == 1

    processor._timeout_s = 0.02
    fake.delay_s = 0.1
    await client.post("/predict", json={"text": "x"})
    assert value(app, "inference_requests_total", version="v1", status="504") == 1
    assert value(app, "inference_rejected_total", version="v1", reason="deadline") == 1


async def test_client_input_never_becomes_a_label(client: AsyncClient, app: FastAPI) -> None:
    for i in range(5):
        await client.post("/predict", json={"text": "x", "version": f"evil-{i}"})
    await client.post("/predict", json={"text": ""})
    assert value(app, "inference_requests_total", version="none", status="404") == 5
    assert value(app, "inference_requests_total", version="none", status="422") == 1
    assert "evil" not in (await client.get("/metrics")).text


async def test_only_prediction_paths_are_counted(client: AsyncClient, app: FastAPI) -> None:
    await client.get("/health")
    assert "inference_requests_total{" not in (await client.get("/metrics")).text


async def test_metrics_endpoint_and_model_info(client: AsyncClient, app: FastAPI) -> None:
    response = await client.get("/metrics")
    assert response.headers["content-type"].startswith("text/plain")
    assert 'model_info{device="cpu",dtype="fp32",model_id="fake/v1",version="v1"} 1.0' in response.text
    assert "process_resident_memory_bytes" in response.text


async def test_unloading_removes_gauges_but_keeps_history() -> None:
    metrics = Metrics()
    details = {"version": "v2", "model_id": "m", "device": "cpu", "dtype": "fp32"}
    metrics.for_version("v2").track_queue_depth(lambda: 0)
    metrics.for_version("v2").batch_size.observe(4)
    metrics.model_loaded(**details, load_time_s=1.5)
    metrics.model_unloaded(**details)
    get = metrics.registry.get_sample_value
    assert get("model_info", details) is None
    assert get("inference_queue_depth", {"version": "v2"}) is None
    assert get("inference_batch_size_count", {"version": "v2"}) == 1


async def test_unknown_gpu_reading_is_nan_not_zero(app: FastAPI) -> None:
    metrics = app.state.inference.metrics
    metrics.set_gpu(GpuInfo(vram_used_bytes=5, utilization_ratio=0.5))
    assert value(app, "gpu_memory_used_bytes") == 5
    metrics.set_gpu(GpuInfo())
    memory = value(app, "gpu_memory_used_bytes")
    assert memory is not None and math.isnan(memory)


async def test_gpu_poll_publishes_the_probe(app: FastAPI) -> None:
    state = app.state.inference
    state.gpu_probe = lambda: GpuInfo(vram_used_bytes=7)
    poll = asyncio.create_task(poll_gpu(state))
    try:
        for _ in range(200):
            if value(app, "gpu_memory_used_bytes") == 7:
                break
            await asyncio.sleep(0.01)
        assert value(app, "gpu_memory_used_bytes") == 7
    finally:
        poll.cancel()
        await asyncio.wait({poll})


ROOT = Path(__file__).parent.parent


def test_dashboard_only_uses_metrics_that_exist() -> None:
    metrics = Metrics()
    exported = {sample.name for family in metrics.registry.collect() for sample in family.samples}
    # Labelled metrics have no samples until used, so take the family names and their suffixes too.
    for family in metrics.registry.collect():
        exported |= {f"{family.name}{suffix}" for suffix in ("", "_total", "_bucket", "_sum", "_count")}
    dashboard = json.loads((ROOT / "monitoring/grafana/dashboards/inference.json").read_text())
    expressions = [t["expr"] for panel in dashboard["panels"] for t in panel.get("targets", [])]
    used = {
        name
        for expr in expressions
        for name in re.findall(r"\b(?:inference|model|gpu|process)_[a-z_]+", expr)
    }
    assert used and used <= exported


@pytest.mark.parametrize(
    "path",
    [
        "compose.yaml",
        "monitoring/prometheus.yml",
        "monitoring/grafana/provisioning/datasources/prometheus.yml",
        "monitoring/grafana/provisioning/dashboards/dashboards.yml",
    ],
)
def test_config_files_parse(path: str) -> None:
    assert yaml.safe_load((ROOT / path).read_text())
