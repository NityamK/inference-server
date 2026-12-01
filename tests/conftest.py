from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.factory import create_app
from app.models.types import GpuInfo
from tests.fakes import FakePredictor


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        model_v1_id="fake/v1",
        model_v2_id=None,
        preload_versions=("v1",),
        default_latest="v1",
        device="cpu",
        dtype="fp32",
        max_batch_size=8,
        max_explicit_batch=20,
        max_text_chars=50,
        gpu_probe_timeout_s=0.2,
        max_queue_size=1000,
        request_timeout_ms=10_000,
        drain_timeout_s=5,
        retry_after_s=3,
        admin_token="s3cret",
    )


@pytest.fixture
def fake() -> FakePredictor:
    return FakePredictor()


@pytest.fixture
async def app(settings: Settings, fake: FakePredictor) -> AsyncIterator[FastAPI]:
    app = create_app(settings, lambda version, _: fake, lambda: GpuInfo(torch_version="fake"))
    # AsyncClient does not run lifespan events.
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    # Starlette re-raises after the catch-all handler responds; we want the response.
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
