import asyncio
from collections import Counter

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.factory import create_app
from app.models.types import GpuInfo
from tests.fakes import FakePredictor

AUTH = {"X-Admin-Token": "s3cret"}


@pytest.fixture
def settings(settings: Settings) -> Settings:
    return settings.model_copy(update={"model_v2_id": "fake/v2"})


@pytest.fixture
def broken() -> set[str]:
    return set()


@pytest.fixture
async def app(settings: Settings, broken: set[str]):  # type: ignore[no-untyped-def]
    def load(version: str, _: Settings) -> FakePredictor:
        if version in broken:
            raise RuntimeError("bad weights")
        return FakePredictor(version, delay_s=0.002)

    app = create_app(settings, load, lambda: GpuInfo())
    async with app.router.lifespan_context(app):
        yield app


async def admin(client: AsyncClient, method: str, path: str, version: str | None = None) -> tuple[int, dict]:
    json = {"version": version} if version else None
    response = await client.request(method, f"/admin/models{path}", json=json, headers=AUTH)
    return response.status_code, response.json()


ROUTES = [
    ("POST", "/admin/models/load"),
    ("POST", "/admin/models/set-latest"),
    ("POST", "/admin/models/rollback"),
    ("DELETE", "/admin/models/v1"),
]


@pytest.mark.parametrize(("method", "path"), ROUTES)
@pytest.mark.parametrize("headers", [{}, {"X-Admin-Token": "wrong"}, {"X-Admin-Token": b"\xff"}])
async def test_admin_needs_the_token(
    client: AsyncClient, method: str, path: str, headers: dict[str, str]
) -> None:
    response = await client.request(method, path, json={"version": "v2"}, headers=headers)
    assert response.status_code == 401
    assert (await client.get("/models")).json()["latest"] == "v1"


async def test_admin_is_disabled_without_a_configured_token(client: AsyncClient, app: FastAPI) -> None:
    state = app.state.inference
    state.settings = state.settings.model_copy(update={"admin_token": None})
    assert (await admin(client, "POST", "/rollback"))[0] == 403


async def test_full_lifecycle(client: AsyncClient) -> None:
    status, body = await admin(client, "POST", "/load", "v2")
    assert (status, body["version"], body["in_flight"]) == (200, "v2", 0)
    assert (await client.post("/predict", json={"text": "x"})).json()["version"] == "v1"

    assert (await admin(client, "POST", "/set-latest", "v2"))[1]["latest"] == "v2"
    assert (await client.post("/predict", json={"text": "x"})).json()["version"] == "v2"
    assert (await client.get("/system")).json()["latest"] == "v2"

    assert (await admin(client, "POST", "/rollback"))[1]["latest"] == "v1"
    status, body = await admin(client, "DELETE", "/v2")
    assert (status, [m["version"] for m in body["models"]]) == (200, ["v1"])
    assert (await client.post("/predict", json={"text": "x", "version": "v2"})).status_code == 404


async def test_errors(client: AsyncClient, broken: set[str]) -> None:
    assert (await admin(client, "POST", "/load", "v9"))[0] == 404
    assert (await admin(client, "POST", "/load", "v1"))[0] == 409
    assert (await admin(client, "POST", "/set-latest", "v2"))[0] == 404
    assert (await admin(client, "POST", "/rollback"))[0] == 409
    assert (await admin(client, "DELETE", "/v1"))[0] == 409
    assert (await admin(client, "DELETE", "/v2"))[0] == 404
    broken.add("v2")
    status, body = await admin(client, "POST", "/load", "v2")
    assert (status, body["error"]["code"]) == (500, "model_load_failed")
    assert "bad weights" in body["error"]["message"]
    assert [m["version"] for m in (await client.get("/models")).json()["models"]] == ["v1"]


async def test_crashed_collector_makes_the_server_not_ready(client: AsyncClient, app: FastAPI) -> None:
    processor = app.state.inference.registry.resolve("v1").processor
    processor._task.cancel()
    await asyncio.wait({processor._task})
    assert (await client.get("/ready")).status_code == 503
    assert (await client.get("/health")).status_code == 200


async def test_swap_under_load_has_no_failures(app: FastAPI) -> None:
    """SPEC 3.4: hammer `latest` through load, switch, rollback and unload; every response is 2xx."""
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    outcomes: Counter[tuple[int, str]] = Counter()
    stop = asyncio.Event()

    async def hammer(client: AsyncClient, worker: int) -> None:
        n = 0
        while not stop.is_set():
            text = f"w{worker}-{n}"
            response = await client.post("/predict", json={"text": text})
            body = response.json()
            outcomes[response.status_code, body.get("version", "error")] += 1
            if response.status_code == 200:
                assert body["label"] == text
            n += 1

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        workers = [asyncio.create_task(hammer(client, i)) for i in range(50)]
        for _ in range(5):
            for method, path, version in [
                ("POST", "/load", "v2"),
                ("POST", "/set-latest", "v2"),
                ("POST", "/rollback", None),
                ("DELETE", "/v2", None),
            ]:
                assert (await admin(client, method, path, version))[0] == 200
                await asyncio.sleep(0.03)
        stop.set()
        await asyncio.wait_for(asyncio.gather(*workers), 10)

    assert {status for status, _ in outcomes} == {200}
    assert {version for _, version in outcomes} == {"v1", "v2"}  # both really served
    assert sum(outcomes.values()) > 100
