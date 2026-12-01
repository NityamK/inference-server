import asyncio
import threading
from collections.abc import AsyncIterator, Awaitable
from concurrent.futures import ThreadPoolExecutor

import pytest

from app.batching.processor import DeadlineExceededError, ProcessorStoppedError
from app.config import Settings
from app.metrics.metrics import Metrics
from app.models.registry import ModelLoadError, ModelRegistry, RegistryError, UnknownVersionError
from tests.fakes import FakePredictor


class Loader:
    """Creates FakePredictors and can be told to block or fail."""

    def __init__(self) -> None:
        self.models: dict[str, FakePredictor] = {}
        self.load_error: Exception | None = None
        self.warmup_error: Exception | None = None
        self.gate: threading.Event | None = None
        self.started = threading.Event()

    def __call__(self, version: str, _: Settings) -> FakePredictor:
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5)
        if self.load_error:
            raise self.load_error
        model = FakePredictor(version)
        if self.warmup_error:
            error = self.warmup_error

            def fail() -> None:
                raise error

            model.warmup_steps = lambda _: [fail]  # type: ignore[method-assign]
        self.models[version] = model
        return model


@pytest.fixture
def loader() -> Loader:
    return Loader()


@pytest.fixture
async def registry(settings: Settings, loader: Loader) -> AsyncIterator[ModelRegistry]:
    two = settings.model_copy(update={"model_v2_id": "fake/v2"})
    with ThreadPoolExecutor(1) as inference, ThreadPoolExecutor(1) as loading:
        registry = ModelRegistry(two, loader, inference=inference, loading=loading, metrics=Metrics())
        await registry.load("v1")
        registry.set_latest("v1")
        yield registry
        await asyncio.wait_for(registry.close(), 5)


async def within[T](awaitable: Awaitable[T], limit_s: float = 2) -> T:
    return await asyncio.wait_for(awaitable, limit_s)


async def ask(registry: ModelRegistry, version: str = "latest", text: str = "hi") -> str:
    handle = registry.resolve(version)
    await handle.predict([text], "id")
    return handle.version


async def test_load_does_not_change_latest(registry: ModelRegistry) -> None:
    await within(registry.load("v2"))
    assert registry.versions == ["v1", "v2"]
    assert await ask(registry) == "v1"
    assert await ask(registry, "v2") == "v2"


async def test_set_latest_and_rollback(registry: ModelRegistry) -> None:
    await within(registry.load("v2"))
    registry.set_latest("v2")
    registry.set_latest("v2")  # no-op: must not make rollback return to v2
    assert await ask(registry) == "v2"
    assert registry.rollback() == "v1"
    assert await ask(registry) == "v1"
    with pytest.raises(RegistryError, match="no earlier version"):
        registry.rollback()
    assert registry.latest == "v1"


async def test_set_latest_requires_a_loaded_version(registry: ModelRegistry) -> None:
    with pytest.raises(UnknownVersionError):
        registry.set_latest("v2")
    assert registry.latest == "v1"


async def test_load_rejects_unconfigured_and_already_loaded(registry: ModelRegistry) -> None:
    with pytest.raises(UnknownVersionError):
        await registry.load("v9")
    with pytest.raises(RegistryError, match="already loaded"):
        await registry.load("v1")


async def test_concurrent_loads_of_one_version_load_it_once(registry: ModelRegistry, loader: Loader) -> None:
    results = await within(asyncio.gather(registry.load("v2"), registry.load("v2"), return_exceptions=True))
    assert sorted(type(r).__name__ for r in results) == ["ModelHandle", "RegistryError"]


@pytest.mark.parametrize("stage", ["load", "warmup"])
async def test_failed_load_changes_nothing_and_can_be_retried(
    registry: ModelRegistry, loader: Loader, stage: str
) -> None:
    setattr(loader, f"{stage}_error", RuntimeError("out of memory"))
    with pytest.raises(ModelLoadError, match="RuntimeError: out of memory"):
        await within(registry.load("v2"))
    assert registry.versions == ["v1"]
    assert registry.latest == "v1"
    if stage == "warmup":
        assert loader.models["v2"].closed  # its memory is released
    loader.load_error = loader.warmup_error = None
    await within(registry.load("v2"))
    assert await ask(registry, "v2") == "v2"


async def test_serving_and_rollback_work_while_a_load_is_running(
    registry: ModelRegistry, loader: Loader
) -> None:
    await within(registry.load("v2"))
    registry.set_latest("v2")
    await within(registry.unload("v1"))
    loader.started.clear()
    loader.gate = threading.Event()
    loading = asyncio.create_task(registry.load("v1"))
    try:
        assert await asyncio.to_thread(loader.started.wait, 2)
        assert await within(ask(registry)) == "v2"
        with pytest.raises(UnknownVersionError):
            registry.resolve("v1")  # not visible before it is warm
        registry.set_latest("v2")
    finally:
        loader.gate.set()
    await within(loading)
    assert await ask(registry, "v1") == "v1"


async def test_unload_refuses_latest_and_unknown(registry: ModelRegistry) -> None:
    with pytest.raises(RegistryError, match="is latest"):
        await registry.unload("v1")
    with pytest.raises(UnknownVersionError):
        await registry.unload("v2")
    assert await ask(registry) == "v1"


async def test_unload_waits_for_in_flight_requests(registry: ModelRegistry, loader: Loader) -> None:
    await within(registry.load("v2"))
    model = loader.models["v2"]
    model.gate = threading.Event()
    requests = [asyncio.create_task(ask(registry, "v2", f"t{i}")) for i in range(20)]  # three batches
    assert await asyncio.to_thread(model.started.wait, 2)
    unloading = asyncio.create_task(registry.unload("v2"))
    await asyncio.sleep(0.05)
    assert not unloading.done() and not model.closed
    with pytest.raises(UnknownVersionError):
        registry.resolve("v2")  # already hidden from new requests
    model.gate.set()
    assert await within(asyncio.gather(*requests)) == ["v2"] * 20
    await within(unloading)
    assert model.closed


async def test_request_resolved_just_before_unload_is_still_answered(
    registry: ModelRegistry, loader: Loader
) -> None:
    await within(registry.load("v2"))
    request = asyncio.create_task(ask(registry, "v2"))
    unloading = asyncio.create_task(registry.unload("v2"))  # runs right after the request's first step
    assert await within(request) == "v2"
    await within(unloading)


async def test_unload_waits_for_a_batch_whose_request_timed_out(
    registry: ModelRegistry, loader: Loader
) -> None:
    await within(registry.load("v2"))
    model = loader.models["v2"]
    model.gate = threading.Event()
    registry.resolve("v2").processor._timeout_s = 0.05
    with pytest.raises(DeadlineExceededError):
        await within(ask(registry, "v2"))
    unloading = asyncio.create_task(registry.unload("v2"))
    await asyncio.sleep(0.05)
    assert not model.closed  # nothing in flight, but the worker is still using it
    model.gate.set()
    await within(unloading)
    assert model.closed


async def test_unloaded_version_leaves_the_history(registry: ModelRegistry) -> None:
    await within(registry.load("v2"))
    registry.set_latest("v2")
    await within(registry.unload("v1"))
    with pytest.raises(RegistryError, match="no earlier version"):
        registry.rollback()


async def test_version_can_be_loaded_again_after_unload(registry: ModelRegistry) -> None:
    for _ in range(3):
        await within(registry.load("v2"))
        assert await ask(registry, "v2") == "v2"
        await within(registry.unload("v2"))


async def test_counts_requests_and_errors(registry: ModelRegistry, loader: Loader) -> None:
    await ask(registry)
    loader.models["v1"].error = RuntimeError("boom")
    with pytest.raises(Exception, match="inference failed"):
        await ask(registry)
    handle = registry.resolve("v1")
    assert (handle.request_count, handle.error_count, handle.in_flight) == (2, 1, 0)


async def test_cancelled_request_does_not_block_unload(registry: ModelRegistry, loader: Loader) -> None:
    await within(registry.load("v2"))
    loader.models["v2"].gate = threading.Event()
    request = asyncio.create_task(ask(registry, "v2"))
    await asyncio.sleep(0.05)
    request.cancel()
    await asyncio.gather(request, return_exceptions=True)
    assert registry.resolve("v2").in_flight == 0
    loader.models["v2"].gate.set()
    await within(registry.unload("v2"))


async def test_load_finishing_after_close_is_discarded(registry: ModelRegistry, loader: Loader) -> None:
    loader.started.clear()
    loader.gate = threading.Event()
    loading = asyncio.create_task(registry.load("v2"))
    assert await asyncio.to_thread(loader.started.wait, 2)
    await within(registry.close())
    loader.gate.set()
    with pytest.raises(RegistryError, match="shutting down"):
        await within(loading)
    assert registry.versions == ["v1"]
    assert loader.models["v2"].closed


async def test_close_stops_every_version(registry: ModelRegistry) -> None:
    await within(registry.load("v2"))
    await within(registry.close())
    for version in ("v1", "v2"):
        with pytest.raises(ProcessorStoppedError):
            await ask(registry, version)


async def test_only_the_first_load_warms_up_at_full_size(registry: ModelRegistry, loader: Loader) -> None:
    await within(registry.load("v2"))
    assert loader.models["v1"].warmup_batch_sizes == [8]  # MAX_BATCH_SIZE in the settings fixture
    assert loader.models["v2"].warmup_batch_sizes == [4]


async def test_other_versions_are_served_between_warmup_steps(
    registry: ModelRegistry, loader: Loader
) -> None:
    v1 = loader.models["v1"]
    loop = asyncio.get_running_loop()
    requests: list[asyncio.Task[str]] = []
    batches_before_step_2: list[int] = []

    def first_step() -> None:
        """Occupies the inference thread until a v1 batch is certainly waiting for it."""
        dispatched = threading.Event()

        def send() -> None:
            requests.append(asyncio.create_task(ask(registry)))
            loop.call_later(0.1, dispatched.set)  # longer than the batch window

        loop.call_soon_threadsafe(send)
        assert dispatched.wait(2)

    def second_step() -> None:
        batches_before_step_2.append(len(v1.batches))

    def load(version: str, settings: Settings) -> FakePredictor:
        model = loader(version, settings)
        model.warmup_steps = lambda _: [first_step, second_step]  # type: ignore[method-assign]
        return model

    registry._load_model = load
    await within(registry.load("v2"))
    assert await within(requests[0]) == "v1"
    assert batches_before_step_2 == [1]
