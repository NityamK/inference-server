import time
from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.api.schemas import (
    BatchItem,
    BatchPredictRequest,
    BatchPredictResponse,
    PredictRequest,
    PredictResponse,
)
from app.batching.processor import (
    DeadlineExceededError,
    InferenceError,
    ProcessorStoppedError,
    QueueFullError,
)
from app.errors import AppError
from app.models.registry import UnknownVersionError
from app.models.types import Prediction
from app.state import AppState, get_state

router = APIRouter()
State = Annotated[AppState, Depends(get_state)]


@router.post("/predict")
async def predict(body: PredictRequest, request: Request, state: State) -> PredictResponse:
    started = time.perf_counter()
    [prediction], version = await _run(state, request, [body.text], body.version)
    return PredictResponse(
        label=prediction.label,
        score=prediction.score,
        version=version,
        latency_ms=_elapsed_ms(started),
        request_id=request.state.request_id,
    )


@router.post("/batch-predict")
async def batch_predict(body: BatchPredictRequest, request: Request, state: State) -> BatchPredictResponse:
    started = time.perf_counter()
    limit = state.settings.max_explicit_batch
    if len(body.texts) > limit:
        raise AppError(422, "validation_error", f"more than {limit} texts")
    predictions, version = await _run(state, request, body.texts, body.version)
    return BatchPredictResponse(
        results=[BatchItem(label=p.label, score=p.score) for p in predictions],
        batch_size=len(predictions),
        latency_ms=_elapsed_ms(started),
        version=version,
        request_id=request.state.request_id,
    )


async def _run(
    state: AppState, request: Request, texts: Sequence[str], version: str
) -> tuple[list[Prediction], str]:
    """Returns the predictions and the concrete version that produced them."""
    settings = state.settings
    retry_after = {"Retry-After": str(settings.retry_after_s)}
    if not state.ready:
        raise AppError(503, "not_ready", "server is not ready", retry_after)
    if any(len(text) > settings.max_text_chars for text in texts):
        raise AppError(422, "validation_error", f"text exceeds {settings.max_text_chars} characters")
    try:
        handle = state.registry.resolve(version)
    except UnknownVersionError as exc:
        raise AppError(404, "unknown_version", str(exc)) from exc

    request.state.version = handle.version  # the metrics label; only ever a loaded version
    # uvicorn does not cancel handlers on client disconnect, so abandoned requests still run.
    try:
        predictions = await handle.predict(texts, request.state.request_id)
    except InferenceError as exc:  # logged with its cause by the processor, once per batch
        raise AppError(500, "model_error", "model inference failed") from exc
    except QueueFullError as exc:
        raise AppError(503, "overloaded", "server is overloaded", retry_after) from exc
    except DeadlineExceededError as exc:
        raise AppError(504, "deadline_exceeded", "request took too long", None) from exc
    except ProcessorStoppedError as exc:
        raise AppError(503, "draining", "server is shutting down", retry_after) from exc
    return predictions, handle.version


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
