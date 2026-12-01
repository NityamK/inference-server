import asyncio
import time
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from app.api import predict, system
from app.batching.processor import BatchProcessor
from app.config import Settings
from app.errors import install_error_handlers
from app.middleware.logging import RequestContextMiddleware
from app.models.types import GpuProbe, ModelLoader
from app.shutdown import drain_on_sigterm
from app.state import INFERENCE_WORKERS, AppState, ServedModel

log = structlog.stdlib.get_logger(__name__)


def create_app(settings: Settings, load_model: ModelLoader, gpu_probe: GpuProbe) -> FastAPI:
    """Dependencies are injected so tests can build the full app without importing torch."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        executor = ThreadPoolExecutor(INFERENCE_WORKERS, thread_name_prefix="inference")
        diagnostics = ThreadPoolExecutor(1, thread_name_prefix="diagnostics")
        state = AppState(settings=settings, executor=executor, diagnostics=diagnostics, gpu_probe=gpu_probe)
        app.state.inference = state
        try:
            await _load_models(state, load_model)
            state.ready = True
            log.info("server_ready", versions=list(state.models), latest=settings.default_latest)
            with drain_on_sigterm(state):
                yield
        finally:
            state.ready = False
            diagnostics.shutdown(wait=False, cancel_futures=True)
            # Before the executor: queued batches still need it.
            await asyncio.gather(*(served.processor.stop() for served in state.models.values()))
            # Idle by now unless a drain timed out, and then waiting for the stuck thread has no bound.
            executor.shutdown(wait=False, cancel_futures=True)
            log.info("server_stopped")

    app = FastAPI(title="ML Inference Server", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)
    app.include_router(predict.router)
    app.include_router(system.router)
    return app


async def _load_models(state: AppState, load_model: ModelLoader) -> None:
    """Any failure propagates and aborts startup: a server without its models should not run."""
    loop = asyncio.get_running_loop()
    for version in state.settings.preload_versions:
        started = time.perf_counter()
        model = await loop.run_in_executor(state.executor, load_model, version, state.settings)
        loaded = time.perf_counter()
        await loop.run_in_executor(state.executor, model.warmup)
        processor = BatchProcessor(
            version=version,
            predict_fn=model.predict_batch,
            max_batch_size=state.settings.max_batch_size,
            batch_window_ms=state.settings.batch_window_ms,
            max_queue_size=state.settings.max_queue_size,
            request_timeout_ms=state.settings.request_timeout_ms,
            drain_timeout_s=state.settings.drain_timeout_s,
            executor=state.executor,
        )
        processor.start()
        state.models[version] = ServedModel(model, processor)  # visible only once warm
        log.info(
            "model_loaded",
            version=version,
            model_id=model.model_id,
            device=model.device,
            dtype=model.dtype,
            load_time_s=round(loaded - started, 3),
            warmup_time_s=round(time.perf_counter() - loaded, 3),
        )
