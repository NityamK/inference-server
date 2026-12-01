import asyncio
import signal
import socket
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx


@asynccontextmanager
async def fake_server(
    *, shutdown_delay_s: float = 0, drain_timeout_s: float = 5, model_delay_s: float = 0
) -> AsyncIterator[tuple[asyncio.subprocess.Process, httpx.AsyncClient]]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    args = [port, shutdown_delay_s, drain_timeout_s, model_delay_s]
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "tests.fake_server", *map(str, args), stdout=asyncio.subprocess.DEVNULL
    )
    try:
        # One connection per request: a pooled idle connection would hide a closed listener.
        limits = httpx.Limits(max_keepalive_connections=0)
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", limits=limits, timeout=10
        ) as client:
            deadline = time.monotonic() + 15
            while True:
                try:
                    if (await client.get("/ready")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline and process.returncode is None, "server did not start"
                await asyncio.sleep(0.05)
            yield process, client
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()


async def test_sigterm_answers_every_accepted_request() -> None:
    async with fake_server(model_delay_s=0.1) as (process, client):
        tasks = [asyncio.create_task(client.post("/predict", json={"text": f"t{i}"})) for i in range(20)]
        await asyncio.sleep(0.25)  # 5 batches of 100 ms: some are done, some queued
        assert not all(task.done() for task in tasks)
        process.send_signal(signal.SIGTERM)
        responses = await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
        assert [(r.status_code, r.json()["label"]) for r in responses] == [(200, f"t{i}") for i in range(20)]
        # uvicorn re-raises the signal after a clean shutdown.
        assert await asyncio.wait_for(process.wait(), timeout=5) == -signal.SIGTERM


async def test_sigterm_flips_ready_before_the_listener_closes() -> None:
    async with fake_server(shutdown_delay_s=1) as (process, client):
        process.send_signal(signal.SIGTERM)
        await asyncio.sleep(0.2)
        ready = await client.get("/ready")
        assert (ready.status_code, ready.json()["error"]["code"]) == (503, "draining")
        assert (await client.post("/predict", json={"text": "late"})).status_code == 200
        await asyncio.wait_for(process.wait(), timeout=5)


async def test_second_sigterm_skips_the_delay() -> None:
    async with fake_server(shutdown_delay_s=60) as (process, _):
        process.send_signal(signal.SIGTERM)
        await asyncio.sleep(0.2)
        process.send_signal(signal.SIGTERM)
        await asyncio.wait_for(process.wait(), timeout=5)
