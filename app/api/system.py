import asyncio
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends

from app.api.schemas import GpuSummary, HealthResponse, ModelSummary, ReadyResponse, SystemResponse
from app.errors import AppError
from app.models.registry import LATEST
from app.models.types import GpuInfo
from app.state import INFERENCE_WORKERS, AppState, get_state

log = structlog.stdlib.get_logger(__name__)
router = APIRouter()
State = Annotated[AppState, Depends(get_state)]


@router.get("/health")
async def health() -> HealthResponse:
    """Liveness: the event loop answers. Deliberately independent of model state."""
    return HealthResponse(status="ok")


@router.get("/ready")
async def ready(state: State) -> ReadyResponse:
    retry_after = {"Retry-After": str(state.settings.retry_after_s)}
    if not state.ready:
        raise AppError(503, "not_ready", "server is not ready", retry_after)
    if state.draining:
        raise AppError(503, "draining", "server is shutting down", retry_after)
    latest = state.registry.resolve(LATEST)
    if not latest.processor.accepting:  # its collector crashed, so every request would fail
        raise AppError(503, "not_ready", "server is not ready", retry_after)
    return ReadyResponse(status="ready", models_loaded=state.registry.versions)


async def _probe_gpu(state: AppState) -> GpuInfo:
    """Never fails: `/system` matters most when the GPU is misbehaving."""
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(state.diagnostics, state.gpu_probe),
            timeout=state.settings.gpu_probe_timeout_s,
        )
    except TimeoutError:  # a hung probe keeps its thread, so later probes time out too
        log.warning("gpu_probe_timeout", timeout_s=state.settings.gpu_probe_timeout_s)
        return GpuInfo()
    except Exception:
        log.exception("gpu_probe_failed")
        return GpuInfo()


@router.get("/system")
async def system(state: State) -> SystemResponse:
    info = await _probe_gpu(state)
    settings = state.settings
    return SystemResponse(
        device_setting=settings.device,
        dtype_setting=settings.dtype,
        torch_version=info.torch_version,
        cuda_version=info.cuda_version,
        gpu=GpuSummary(
            name=info.name,
            torch_allocated_bytes=info.torch_allocated_bytes,
            torch_reserved_bytes=info.torch_reserved_bytes,
            vram_used_bytes=info.vram_used_bytes,
            vram_total_bytes=info.vram_total_bytes,
            utilization_ratio=info.utilization_ratio,
        ),
        models=[
            ModelSummary(version=m.version, model_id=m.model_id, device=m.device, dtype=m.dtype)
            for m in (handle.predictor for handle in state.registry.handles)
        ],
        latest=state.registry.latest,
        executor_max_workers=INFERENCE_WORKERS,
        max_batch_size=settings.max_batch_size,
        batch_window_ms=settings.batch_window_ms,
        max_seq_len=settings.max_seq_len,
        max_queue_size=settings.max_queue_size,
        request_timeout_ms=settings.request_timeout_ms,
    )
