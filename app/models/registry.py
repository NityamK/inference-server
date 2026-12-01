"""Model versions: load, switch, roll back and unload while requests are being served."""

import asyncio
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Executor
from contextlib import contextmanager
from datetime import UTC, datetime

import structlog

from app.batching.processor import BatchProcessor, release_locals
from app.config import Settings
from app.metrics.metrics import Metrics
from app.models.types import ModelLoader, Prediction, Predictor

log = structlog.stdlib.get_logger(__name__)

LATEST = "latest"


class RegistryError(Exception):
    """The request conflicts with the registry's current state. Nothing was changed."""


class UnknownVersionError(RegistryError):
    pass


class ModelLoadError(RuntimeError):
    """Loading or warming up a version failed. The registry is unchanged."""


class ModelHandle:
    """One loaded version with its own queue, so it can be drained without touching the others."""

    def __init__(self, predictor: Predictor, processor: BatchProcessor, load_time_s: float) -> None:
        self.predictor = predictor
        self.processor = processor
        self.load_time_s = load_time_s
        self.loaded_at = datetime.now(UTC)
        self.request_count = 0
        self.error_count = 0
        self.in_flight = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def version(self) -> str:
        return self.predictor.version

    @contextmanager
    def track(self) -> Iterator["ModelHandle"]:
        """Counts one request. The version is not unloaded while any is inside."""
        self.in_flight += 1
        self.request_count += 1
        self._idle.clear()
        try:
            yield self
        except Exception:
            self.error_count += 1
            raise
        finally:
            self.in_flight -= 1
            if self.in_flight == 0:
                self._idle.set()

    async def predict(self, texts: Sequence[str], request_id: str) -> list[Prediction]:
        with self.track():
            return await self.processor.submit_many(texts, request_id)

    async def wait_idle(self) -> None:
        await self._idle.wait()


class ModelRegistry:
    """Use only from the event loop.

    Methods without `await` (resolve, set_latest, rollback) are atomic because nothing else runs in between,
    so they need no lock and work while a load is in progress. The lock serializes load and unload, which
    span many awaits. A version becomes visible, and stops being visible, in a single step.
    """

    def __init__(
        self,
        settings: Settings,
        load_model: ModelLoader,
        *,
        inference: Executor,
        loading: Executor,
        metrics: Metrics,
    ) -> None:
        self._settings = settings
        self._load_model = load_model
        self._inference = inference
        # Separate from inference: reading weights takes seconds, and requests would wait behind it.
        self._loading = loading
        self._metrics = metrics
        self._handles: dict[str, ModelHandle] = {}
        self._retiring: set[ModelHandle] = set()  # unload in progress; close() must stop these too
        self._latest: str | None = None
        self._history: list[str] = []
        self._mutation = asyncio.Lock()
        self._closed = False

    @property
    def latest(self) -> str | None:
        return self._latest

    @property
    def handles(self) -> list[ModelHandle]:
        return list(self._handles.values())

    @property
    def versions(self) -> list[str]:
        return list(self._handles)

    def resolve(self, version: str) -> ModelHandle:
        """The caller must use the handle before its next await (see `ModelHandle.predict`): that is what
        keeps an unload from starting between the lookup and the in-flight count."""
        name = self._latest if version == LATEST else version
        handle = self._handles.get(name) if name is not None else None
        if handle is None:
            raise UnknownVersionError(f"unknown model version {version!r}")
        return handle

    def set_latest(self, version: str) -> None:
        if version not in self._handles:
            raise UnknownVersionError(f"version {version!r} is not loaded")
        if version == self._latest:
            return
        if self._latest is not None:
            self._history.append(self._latest)
        previous, self._latest = self._latest, version
        log.info("latest_changed", previous=previous, latest=version)

    def rollback(self) -> str:
        """Back to the version that was latest before. Unloading removes a version from the history."""
        if not self._history:
            raise RegistryError("there is no earlier version to roll back to")
        previous, self._latest = self._latest, self._history.pop()
        log.info("latest_rolled_back", previous=previous, latest=self._latest)
        return self._latest

    async def load(self, version: str) -> ModelHandle:
        """Load and warm up, then make visible. Does not change `latest`."""
        if version not in self._settings.model_ids:
            raise UnknownVersionError(f"no model ID configured for version {version!r}")
        async with self._mutation:
            if self._closed:
                raise RegistryError("server is shutting down")
            if version in self._handles:
                raise RegistryError(f"version {version!r} is already loaded")
            started = time.perf_counter()
            predictor = await self._load_and_warm_up(version)
            if self._closed:  # shutdown began meanwhile, so nobody would stop this processor
                await self._close_predictor(predictor)
                raise RegistryError("server is shutting down")
            settings = self._settings
            processor = BatchProcessor(
                version=version,
                predict_fn=predictor.predict_batch,
                max_batch_size=settings.max_batch_size,
                batch_window_ms=settings.batch_window_ms,
                max_queue_size=settings.max_queue_size,
                request_timeout_ms=settings.request_timeout_ms,
                drain_timeout_s=settings.drain_timeout_s,
                executor=self._inference,
                metrics=self._metrics.for_version(version),
            )
            processor.start()
            handle = ModelHandle(predictor, processor, time.perf_counter() - started)
            self._handles[version] = handle
        self._metrics.model_loaded(
            version=version,
            model_id=predictor.model_id,
            device=predictor.device,
            dtype=predictor.dtype,
            load_time_s=handle.load_time_s,
        )
        log.info(
            "model_loaded",
            version=version,
            model_id=predictor.model_id,
            device=predictor.device,
            dtype=predictor.dtype,
            load_time_s=round(handle.load_time_s, 3),
        )
        return handle

    async def unload(self, version: str) -> None:
        """Hide the version, wait for its requests, stop its queue, free its memory."""
        async with self._mutation:
            if version not in self._handles:
                raise UnknownVersionError(f"version {version!r} is not loaded")
            if version == self._latest:
                raise RegistryError(f"version {version!r} is latest; switch latest first")
            # One step, no await: from here on no new request can find it.
            handle = self._handles.pop(version)
            self._history = [v for v in self._history if v != version]
            self._retiring.add(handle)
            await handle.wait_idle()  # bounded: every request has a deadline
            await handle.processor.stop()  # a timed-out request may have left its batch running
            await self._close_predictor(handle.predictor)
            self._retiring.discard(handle)
            model = handle.predictor
            self._metrics.model_unloaded(
                version=version, model_id=model.model_id, device=model.device, dtype=model.dtype
            )
        log.info("model_unloaded", version=version, requests=handle.request_count)

    async def close(self) -> None:
        """Shutdown: stop accepting, drain every version. Does not wait for a load or unload in progress."""
        self._closed = True
        handles = [*self._handles.values(), *self._retiring]
        await asyncio.gather(*(handle.processor.stop() for handle in handles))

    async def _load_and_warm_up(self, version: str) -> Predictor:
        loop = asyncio.get_running_loop()
        predictor: Predictor | None = None
        try:
            predictor = await loop.run_in_executor(self._loading, self._load_model, version, self._settings)
            # Forward passes, so they belong on the inference thread with all the others. While other
            # versions are serving, small steps as separate jobs let their batches run in between.
            settings = self._settings
            batch_size = settings.hot_load_warmup_batch if self._latest else settings.max_batch_size
            for step in predictor.warmup_steps(batch_size):
                await loop.run_in_executor(self._inference, step)
        except Exception as exc:
            log.exception("model_load_failed", version=version)
            reason = f"loading {version!r} failed: {type(exc).__name__}: {exc}"
            release_locals(exc)  # they hold tensors; drop them before asking for the memory back
            if predictor is not None:
                await self._close_predictor(predictor)
            raise ModelLoadError(reason) from None
        return predictor

    async def _close_predictor(self, predictor: Predictor) -> None:
        """On the inference thread, so it runs after any batch already using the model."""
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._inference, predictor.close)
        except Exception:
            log.exception("model_close_failed", version=predictor.version)
