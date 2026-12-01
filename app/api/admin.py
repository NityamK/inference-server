"""Model management. Changes what every client is served, so all of it needs the admin token."""

import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Path

from app.api.schemas import ModelDetail, ModelsResponse, Version, VersionRequest
from app.errors import AppError
from app.models.registry import ModelHandle, ModelLoadError, RegistryError, UnknownVersionError
from app.state import AppState, get_state

State = Annotated[AppState, Depends(get_state)]


async def require_admin(
    state: State, token: Annotated[str | None, Header(alias="X-Admin-Token")] = None
) -> None:
    expected = state.settings.admin_token
    if expected is None:
        raise AppError(403, "admin_disabled", "ADMIN_TOKEN is not configured")
    # Bytes: compare_digest rejects non-ASCII strings. Constant time, so timing does not leak the token.
    if token is None or not secrets.compare_digest(token.encode(), expected.get_secret_value().encode()):
        raise AppError(401, "unauthorized", "missing or invalid X-Admin-Token")


router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])
public = APIRouter()


def _detail(handle: ModelHandle) -> ModelDetail:
    model = handle.predictor
    return ModelDetail(
        version=model.version,
        model_id=model.model_id,
        device=model.device,
        dtype=model.dtype,
        loaded_at=handle.loaded_at,
        load_time_s=round(handle.load_time_s, 3),
        request_count=handle.request_count,
        error_count=handle.error_count,
        in_flight=handle.in_flight,
    )


def _models(state: AppState) -> ModelsResponse:
    registry = state.registry
    return ModelsResponse(latest=registry.latest, models=[_detail(h) for h in registry.handles])


def _to_app_error(exc: RegistryError | ModelLoadError) -> AppError:
    if isinstance(exc, ModelLoadError):
        return AppError(500, "model_load_failed", str(exc))
    if isinstance(exc, UnknownVersionError):
        return AppError(404, "unknown_version", str(exc))
    return AppError(409, "conflict", str(exc))


@public.get("/models")
async def models(state: State) -> ModelsResponse:
    return _models(state)


@router.post("/models/load")
async def load(body: VersionRequest, state: State) -> ModelDetail:
    try:
        return _detail(await state.registry.load(body.version))
    except (RegistryError, ModelLoadError) as exc:
        raise _to_app_error(exc) from exc


@router.post("/models/set-latest")
async def set_latest(body: VersionRequest, state: State) -> ModelsResponse:
    try:
        state.registry.set_latest(body.version)
    except RegistryError as exc:
        raise _to_app_error(exc) from exc
    return _models(state)


@router.post("/models/rollback")
async def rollback(state: State) -> ModelsResponse:
    try:
        state.registry.rollback()
    except RegistryError as exc:
        raise _to_app_error(exc) from exc
    return _models(state)


@router.delete("/models/{version}")
async def unload(version: Annotated[Version, Path()], state: State) -> ModelsResponse:
    try:
        await state.registry.unload(version)
    except RegistryError as exc:
        raise _to_app_error(exc) from exc
    return _models(state)
