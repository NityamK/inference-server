import asyncio
import time
from typing import Annotated

import structlog
from fastapi import APIRouter, Depends, Request

from app.api.schemas import PredictRequest, PredictResponse
from app.errors import AppError
from app.state import AppState, get_state

log = structlog.stdlib.get_logger(__name__)
router = APIRouter()


@router.post("/predict")
async def predict(
    body: PredictRequest, request: Request, state: Annotated[AppState, Depends(get_state)]
) -> PredictResponse:
    started = time.perf_counter()
    settings = state.settings
    if not state.ready:
        raise AppError(503, "not_ready", "server is not ready", {"Retry-After": str(settings.retry_after_s)})
    if len(body.text) > settings.max_text_chars:
        raise AppError(422, "validation_error", f"text exceeds {settings.max_text_chars} characters")
    model = state.resolve(body.version)
    if model is None:
        raise AppError(404, "unknown_version", f"unknown model version {body.version!r}")

    loop = asyncio.get_running_loop()
    try:
        # Phase 2 replaces this direct call with BatchProcessor.submit().
        # Cancelling this await drops a job that has not started; a running forward pass completes.
        # uvicorn does not cancel handlers on client disconnect, so abandoned requests still run here.
        [prediction] = await loop.run_in_executor(state.executor, model.predict_batch, [body.text])
    except Exception as exc:  # CancelledError is a BaseException, so it passes through
        log.exception("model_error", version=model.version)
        raise AppError(500, "model_error", "model inference failed") from exc

    return PredictResponse(
        label=prediction.label,
        score=prediction.score,
        version=model.version,
        latency_ms=round((time.perf_counter() - started) * 1000, 3),
        request_id=request.state.request_id,
    )
