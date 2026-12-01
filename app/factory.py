import asyncio
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from app.api import admin, predict, system
from app.config import Settings
from app.errors import install_error_handlers
from app.metrics.gpu import poll_gpu
from app.metrics.metrics import Metrics
from app.middleware.logging import RequestContextMiddleware
from app.models.registry import ModelRegistry
from app.models.types import GpuProbe, ModelLoader
from app.shutdown import drain_on_sigterm
from app.state import INFERENCE_WORKERS, AppState

log = structlog.stdlib.get_logger(__name__)


def create_app(settings: Settings, load_model: ModelLoader, gpu_probe: GpuProbe) -> FastAPI:
    """Dependencies are injected so tests can build the full app without importing torch."""

    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        executor = ThreadPoolExecutor(INFERENCE_WORKERS, thread_name_prefix="inference")
        loading = ThreadPoolExecutor(1, thread_name_prefix="loading")
        diagnostics = ThreadPoolExecutor(1, thread_name_prefix="diagnostics")
        registry = ModelRegistry(settings, load_model, inference=executor, loading=loading, metrics=metrics)
        state = AppState(
            settings=settings,
            executor=executor,
            diagnostics=diagnostics,
            gpu_probe=gpu_probe,
            registry=registry,
            metrics=metrics,
        )
        app.state.inference = state
        gpu_poll: asyncio.Task[None] | None = None
        try:
            # Any failure propagates and aborts startup: a server without its models should not run.
            for version in settings.preload_versions:
                await registry.load(version)
            registry.set_latest(settings.default_latest)
            state.ready = True
            log.info("server_ready", versions=registry.versions, latest=registry.latest)
            gpu_poll = asyncio.create_task(poll_gpu(state), name="gpu-poll")
            with drain_on_sigterm(state):
                yield
        finally:
            state.ready = False
            if gpu_poll is not None:
                gpu_poll.cancel()
                await asyncio.wait({gpu_poll})
            diagnostics.shutdown(wait=False, cancel_futures=True)
            loading.shutdown(wait=False, cancel_futures=True)
            # Before the executor: queued batches still need it.
            await registry.close()
            # Idle by now unless a drain timed out, and then waiting for the stuck thread has no bound.
            executor.shutdown(wait=False, cancel_futures=True)
            log.info("server_stopped")

    app = FastAPI(title="ML Inference Server", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware, metrics=metrics)
    install_error_handlers(app)
    app.include_router(predict.router)
    app.include_router(system.router)
    app.include_router(admin.public)
    app.include_router(admin.router)
    return app
