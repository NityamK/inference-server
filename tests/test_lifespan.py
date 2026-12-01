import asyncio
import threading
import time
from collections.abc import Callable

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.factory import create_app
from app.models.types import GpuInfo
from tests.fakes import FakePredictor


def _probe() -> GpuInfo:
    return GpuInfo(torch_version="fake")


async def test_model_is_warm_before_ready_and_not_ready_after_shutdown(settings: Settings) -> None:
    fake = FakePredictor()
    app = create_app(settings, lambda version, _: fake, _probe)
    async with app.router.lifespan_context(app):
        assert fake.warmed_up
        assert app.state.inference.ready
    assert not app.state.inference.ready


async def test_load_and_warmup_run_off_the_event_loop(settings: Settings) -> None:
    load_threads: list[str] = []
    fake = FakePredictor()

    def load(version: str, _: Settings) -> FakePredictor:
        load_threads.append(threading.current_thread().name)
        return fake

    app = create_app(settings, load, _probe)
    async with app.router.lifespan_context(app):
        # Loading must not occupy the inference thread; warmup is a forward pass, so it must use it.
        assert load_threads == ["loading_0"]
        assert fake.threads == ["inference_0"]


@pytest.mark.parametrize("fail_at", ["load", "warmup"])
async def test_startup_failure_propagates_and_stops_the_executor(settings: Settings, fail_at: str) -> None:
    class BadWarmup(FakePredictor):
        def warmup_steps(self, batch_size: int) -> list[Callable[[], object]]:
            raise RuntimeError("bad model")

    def load(version: str, _: Settings) -> FakePredictor:
        if fail_at == "load":
            raise RuntimeError("bad model")
        return BadWarmup()

    app = create_app(settings, load, _probe)
    with pytest.raises(RuntimeError, match="bad model"):
        async with app.router.lifespan_context(app):
            pytest.fail("startup should not complete")

    state = app.state.inference
    assert not state.ready
    assert state.registry.versions == []
    with pytest.raises(RuntimeError, match="after shutdown"):
        state.executor.submit(int)


async def test_shutdown_is_not_blocked_by_hung_gpu_probes(settings: Settings) -> None:
    release = threading.Event()

    def hung() -> GpuInfo:
        release.wait(5)
        return GpuInfo()

    app = create_app(settings, lambda version, _: FakePredictor(), hung)
    try:
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await asyncio.gather(*(client.get("/system") for _ in range(40)))
            started = time.perf_counter()
        assert time.perf_counter() - started < 1
    finally:
        release.set()


async def test_shutdown_answers_queued_requests(settings: Settings) -> None:
    gate = threading.Event()
    fake = FakePredictor(gate=gate)
    app = create_app(settings, lambda version, _: fake, _probe)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            # Three batches of 8: one running, two queued when shutdown begins.
            tasks = [asyncio.create_task(client.post("/predict", json={"text": f"t{i}"})) for i in range(24)]
            assert await asyncio.to_thread(fake.started.wait, 5)
            await asyncio.sleep(0.05)
            assert not any(task.done() for task in tasks)
            threading.Timer(0.1, gate.set).start()
        responses = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5)
    assert [r.json()["label"] for r in responses] == [f"t{i}" for i in range(24)]


async def test_second_version_failing_to_load_aborts_startup(settings: Settings) -> None:
    def load(version: str, _: Settings) -> FakePredictor:
        if version == "v2":
            raise RuntimeError("bad v2")
        return FakePredictor(version)

    two = settings.model_copy(update={"model_v2_id": "fake/v2", "preload_versions": ("v1", "v2")})
    app = create_app(two, load, _probe)
    with pytest.raises(RuntimeError, match="bad v2"):
        async with app.router.lifespan_context(app):
            pytest.fail("startup should not complete")
    assert not app.state.inference.ready
