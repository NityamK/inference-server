import asyncio
import threading
import time

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.models.types import GpuInfo
from tests.fakes import FakePredictor


async def test_predict_returns_prediction_and_metadata(client: AsyncClient) -> None:
    response = await client.post("/predict", json={"text": "hello"}, headers={"X-Request-ID": "abc"})
    assert response.status_code == 200
    body = response.json()
    assert body.pop("latency_ms") >= 0
    assert body == {"label": "hello", "score": 1.0, "version": "v1", "request_id": "abc"}


@pytest.mark.parametrize("version", ["latest", "v1"])
async def test_version_resolution(client: AsyncClient, version: str) -> None:
    response = await client.post("/predict", json={"text": "hi", "version": version})
    assert response.json()["version"] == "v1"


async def test_concurrent_requests_share_batches(client: AsyncClient, fake: FakePredictor) -> None:
    await asyncio.gather(*(client.post("/predict", json={"text": f"t{i}"}) for i in range(8)))
    assert len(fake.batches) < 8


async def test_batch_predict_returns_results_in_order(client: AsyncClient, fake: FakePredictor) -> None:
    texts = [f"t{i}" for i in range(20)]  # at the limit, and larger than MAX_BATCH_SIZE
    response = await client.post("/batch-predict", json={"texts": texts}, headers={"X-Request-ID": "abc"})
    assert response.status_code == 200
    body = response.json()
    assert body.pop("latency_ms") >= 0
    assert body == {
        "results": [{"label": text, "score": 1.0} for text in texts],
        "batch_size": 20,
        "version": "v1",
        "request_id": "abc",
    }
    assert [len(batch) for batch in fake.batches] == [8, 8, 4]


@pytest.mark.parametrize(
    "texts", [None, [], "abc", ["ok", ""], ["ok", "  "], ["ok", 5], ["ok", "x" * 51], ["x"] * 21]
)
async def test_invalid_batch_is_422(client: AsyncClient, fake: FakePredictor, texts: object) -> None:
    response = await client.post("/batch-predict", json={"texts": texts})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert fake.batches == []


async def test_batch_predict_errors(client: AsyncClient, app: FastAPI, fake: FakePredictor) -> None:
    async def call(version: str = "latest") -> tuple[int, str]:
        response = await client.post("/batch-predict", json={"texts": ["a", "b"], "version": version})
        return response.status_code, response.json()["error"]["code"]

    assert await call("v9") == (404, "unknown_version")
    fake.error = RuntimeError("boom")
    assert await call() == (500, "model_error")
    app.state.inference.ready = False
    assert await call() == (503, "not_ready")


async def test_stopped_processor_is_503(client: AsyncClient, app: FastAPI) -> None:
    await app.state.inference.registry.resolve("v1").processor.stop()
    response = await client.post("/predict", json={"text": "hi"})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "3"
    assert response.json()["error"]["code"] == "draining"


async def test_unknown_version_is_404(client: AsyncClient) -> None:
    response = await client.post("/predict", json={"text": "hi", "version": "v9"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_version"


@pytest.mark.parametrize(
    "payload", [{}, {"text": ""}, {"text": "  \n"}, {"text": 5}, {"text": "x" * 51}, {"text": None}]
)
async def test_invalid_input_is_422(
    client: AsyncClient, fake: FakePredictor, payload: dict[str, object]
) -> None:
    response = await client.post("/predict", json=payload)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert fake.batches == []


async def test_text_at_limit_is_accepted(client: AsyncClient) -> None:
    assert (await client.post("/predict", json={"text": "x" * 50})).status_code == 200


async def test_malformed_json_is_422(client: AsyncClient) -> None:
    response = await client.post(
        "/predict", content=b'{"text": secret', headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert "secret" not in response.text


async def test_model_failure_is_500_and_server_keeps_serving(
    client: AsyncClient, fake: FakePredictor
) -> None:
    fake.error = RuntimeError("CUDA secret detail")
    response = await client.post("/predict", json={"text": "hi"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "model_error"
    assert "secret" not in response.text

    fake.error = None
    assert (await client.post("/predict", json={"text": "hi"})).status_code == 200


async def test_event_loop_stays_responsive_during_inference(client: AsyncClient, fake: FakePredictor) -> None:
    fake.gate = threading.Event()
    pending = asyncio.create_task(client.post("/predict", json={"text": "slow"}))
    try:
        assert await asyncio.to_thread(fake.started.wait, 5)
        health = await asyncio.wait_for(client.get("/health"), timeout=2)
        assert health.status_code == 200
        assert not pending.done()
    finally:
        fake.gate.set()
    assert (await pending).json()["label"] == "slow"


async def test_model_only_runs_on_the_inference_thread(client: AsyncClient, fake: FakePredictor) -> None:
    await asyncio.gather(*(client.post("/predict", json={"text": f"t{i}"}) for i in range(10)))
    assert fake.warmed_up and fake.batches
    assert set(fake.threads) == {"inference_0"}


async def test_ready(client: AsyncClient) -> None:
    response = await client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "models_loaded": ["v1"]}


async def test_not_ready_rejects_but_stays_alive(client: AsyncClient, app: FastAPI) -> None:
    app.state.inference.ready = False
    for response in (await client.get("/ready"), await client.post("/predict", json={"text": "hi"})):
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "3"
        assert response.json()["error"]["code"] == "not_ready"
    assert (await client.get("/health")).status_code == 200


async def test_system_without_gpu(client: AsyncClient) -> None:
    body = (await client.get("/system")).json()
    assert body["gpu"]["name"] is None
    assert body["executor_max_workers"] == 1
    assert body["models"] == [{"version": "v1", "model_id": "fake/v1", "device": "cpu", "dtype": "fp32"}]


@pytest.mark.parametrize(("method", "path", "status"), [("GET", "/nope", 404), ("GET", "/predict", 405)])
async def test_framework_errors_use_the_envelope(
    client: AsyncClient, method: str, path: str, status: int
) -> None:
    response = await client.request(method, path)
    assert response.status_code == status
    assert set(response.json()["error"]) == {"code", "message", "request_id"}


async def test_system_survives_a_failing_probe(client: AsyncClient, app: FastAPI) -> None:
    def broken() -> GpuInfo:
        raise RuntimeError("GPU fell off the bus")

    app.state.inference.gpu_probe = broken
    response = await client.get("/system")
    assert response.status_code == 200
    assert response.json()["gpu"]["name"] is None


async def test_system_times_out_a_hung_probe(client: AsyncClient, app: FastAPI) -> None:
    release = threading.Event()
    calls: list[int] = []

    def hung() -> GpuInfo:
        calls.append(1)
        release.wait(5)
        return GpuInfo(name="too late")

    app.state.inference.gpu_probe = hung
    try:
        started = time.perf_counter()
        responses = await asyncio.gather(*(client.get("/system") for _ in range(40)))
        assert time.perf_counter() - started < 2
        assert {(r.status_code, r.json()["gpu"]["name"]) for r in responses} == {(200, None)}
        # Timed-out probes still queued behind the hung one are dropped, not run later.
        assert len(calls) == 1
        assert (await client.post("/predict", json={"text": "hi"})).status_code == 200
    finally:
        release.set()


async def test_cancelled_queued_request_never_reaches_the_model(
    client: AsyncClient, fake: FakePredictor
) -> None:
    fake.gate = threading.Event()
    running = asyncio.create_task(client.post("/predict", json={"text": "running"}))
    try:
        assert await asyncio.to_thread(fake.started.wait, 5)
        queued = asyncio.create_task(client.post("/predict", json={"text": "queued"}))
        await asyncio.sleep(0.05)
        queued.cancel()
        await asyncio.gather(queued, return_exceptions=True)
    finally:
        fake.gate.set()
    assert (await running).status_code == 200
    assert (await client.post("/predict", json={"text": "next"})).status_code == 200
    assert fake.batches == [["running"], ["next"]]


async def test_batch_validation_error_does_not_grow_with_the_input(client: AsyncClient) -> None:
    response = await client.post("/batch-predict", json={"texts": [1] * 10_000})
    assert response.status_code == 422
    assert len(response.content) < 1000  # one error, not one per element


async def test_full_queue_is_503_with_retry_after(
    client: AsyncClient, app: FastAPI, fake: FakePredictor
) -> None:
    fake.gate = threading.Event()
    running = asyncio.create_task(client.post("/predict", json={"text": "running"}))
    try:
        assert await asyncio.to_thread(fake.started.wait, 5)
        app.state.inference.registry.resolve("v1").processor._max_queue_size = 10
        response = await client.post("/batch-predict", json={"texts": ["x"] * 11})
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "3"
        assert response.json()["error"]["code"] == "overloaded"
    finally:
        fake.gate.set()
    assert (await running).status_code == 200


async def test_deadline_is_504(client: AsyncClient, app: FastAPI, fake: FakePredictor) -> None:
    app.state.inference.registry.resolve("v1").processor._timeout_s = 0.05
    fake.gate = threading.Event()
    try:
        response = await asyncio.wait_for(client.post("/predict", json={"text": "slow"}), timeout=2)
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "deadline_exceeded"
    finally:
        fake.gate.set()


async def test_draining_is_visible_on_ready_but_still_serves(client: AsyncClient, app: FastAPI) -> None:
    app.state.inference.draining = True
    response = await client.get("/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "draining"
    assert (await client.get("/health")).status_code == 200
    assert (await client.post("/predict", json={"text": "hi"})).status_code == 200
