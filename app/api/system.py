from typing import Annotated

from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.schemas import GpuSummary, HealthResponse, ModelSummary, ReadyResponse, SystemResponse
from app.errors import AppError
from app.metrics.gpu import probe_gpu_safely
from app.models.registry import LATEST
from app.state import INFERENCE_WORKERS, AppState, get_state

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


@router.get("/metrics")
async def metrics(state: State) -> Response:
    return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)


@router.get("/system")
async def system(state: State) -> SystemResponse:
    info = await probe_gpu_safely(state)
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
