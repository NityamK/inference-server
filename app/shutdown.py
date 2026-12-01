"""SIGTERM handling that lets load balancers notice a shutdown before connections are refused."""

import asyncio
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import structlog

from app.state import AppState

log = structlog.stdlib.get_logger(__name__)


@contextmanager
def drain_on_sigterm(state: AppState) -> Iterator[None]:
    """On SIGTERM report not-ready, keep serving for `shutdown_delay_s`, then let uvicorn shut down.

    uvicorn alone closes its listeners first and runs lifespan shutdown last, so nothing the app does in
    lifespan can make `/ready` fail while a probe can still reach it. A second SIGTERM skips the delay.
    Does nothing when no server installed a SIGTERM handler, as in the tests.
    """
    server_handler = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is not threading.main_thread() or not callable(server_handler):
        yield
        return

    loop = asyncio.get_running_loop()
    timer: asyncio.TimerHandle | None = None

    def on_sigterm() -> None:
        nonlocal timer
        if timer is not None:
            timer.cancel()
        delay_s = 0.0 if state.draining else state.settings.shutdown_delay_s
        state.draining = True
        log.info("shutdown_requested", delay_s=delay_s)
        timer = loop.call_later(delay_s, server_handler, signal.SIGTERM, None)

    loop.add_signal_handler(signal.SIGTERM, on_sigterm)
    try:
        yield
    finally:
        if timer is not None:
            timer.cancel()
        loop.remove_signal_handler(signal.SIGTERM)
        signal.signal(signal.SIGTERM, server_handler)
