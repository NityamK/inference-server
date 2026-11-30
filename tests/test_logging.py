import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterator

import pytest
import structlog
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from httpx import AsyncClient
from structlog.testing import capture_logs

from app.logging_config import configure_logging


async def test_request_id_is_echoed(client: AsyncClient) -> None:
    response = await client.get("/health", headers={"X-Request-ID": "trace-1"})
    assert response.headers["X-Request-ID"] == "trace-1"


@pytest.mark.parametrize("bad", ["", "has space", "x" * 129, 'inject"}', "semi;colon"])
async def test_invalid_request_id_is_replaced(client: AsyncClient, bad: str) -> None:
    response = await client.get("/health", headers={"X-Request-ID": bad})
    assert len(response.headers["X-Request-ID"]) == 36


async def test_unhandled_error_keeps_request_id(client: AsyncClient, app: FastAPI) -> None:
    async def boom() -> None:
        raise RuntimeError("secret detail")

    app.add_api_route("/boom", boom)
    response = await client.get("/boom", headers={"X-Request-ID": "trace-2"})
    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "trace-2"
    assert response.json()["error"] == {
        "code": "internal_error",
        "message": "internal server error",
        "request_id": "trace-2",
    }


async def test_concurrent_requests_do_not_mix_ids(client: AsyncClient) -> None:
    async def call(i: int) -> tuple[dict[str, object], str]:
        response = await client.post("/predict", json={"text": f"t{i}"}, headers={"X-Request-ID": f"id-{i}"})
        return response.json(), response.headers["X-Request-ID"]

    for i, (body, header) in enumerate(await asyncio.gather(*(call(i) for i in range(50)))):
        assert (body["label"], body["request_id"], header) == (f"t{i}", f"id-{i}", f"id-{i}")


async def test_access_log_has_request_id_and_no_user_text(client: AsyncClient) -> None:
    with capture_logs(processors=[structlog.contextvars.merge_contextvars]) as logs:
        await client.post("/predict", json={"text": "private words"}, headers={"X-Request-ID": "trace-3"})
    [entry] = [e for e in logs if e["event"] == "request_completed"]
    assert entry["request_id"] == "trace-3"
    assert entry["status"] == 200
    assert entry["latency_ms"] >= 0
    assert "private words" not in str(logs)


async def test_error_after_response_start_logs_the_status_the_client_saw(
    client: AsyncClient, app: FastAPI
) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b"partial"
        raise RuntimeError("mid-stream")

    async def stream() -> StreamingResponse:
        return StreamingResponse(chunks())

    app.add_api_route("/stream", stream)
    with capture_logs() as logs:
        await client.get("/stream")
    [entry] = [e for e in logs if e["event"] == "request_completed"]
    assert entry["status"] == 200
    assert any(e["event"] == "unhandled_exception" for e in logs)


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers, root.level = handlers, level
    logging.getLogger("uvicorn.access").disabled = False
    structlog.reset_defaults()


@pytest.mark.usefixtures("restore_logging")
def test_our_logs_and_stdlib_logs_are_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    structlog.stdlib.get_logger("app").info("ours", version="v1")
    logging.getLogger("uvicorn.error").warning("theirs")
    structlog.stdlib.get_logger("app").debug("hidden")

    ours, theirs = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert (ours["event"], ours["level"], ours["version"]) == ("ours", "info", "v1")
    assert (theirs["event"], theirs["level"]) == ("theirs", "warning")
    assert "ts" in ours
    assert "ts" in theirs
