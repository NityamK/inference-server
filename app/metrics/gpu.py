import asyncio

import structlog

from app.models.types import GpuInfo
from app.state import AppState

log = structlog.stdlib.get_logger(__name__)


async def probe_gpu_safely(state: AppState) -> GpuInfo:
    """Never fails: it matters most when the GPU is misbehaving."""
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(state.diagnostics, state.gpu_probe),
            timeout=state.settings.gpu_probe_timeout_s,
        )
    except TimeoutError:  # a hung probe keeps its thread, so later probes time out too
        log.warning("gpu_probe_timeout", timeout_s=state.settings.gpu_probe_timeout_s)
    except Exception:
        log.exception("gpu_probe_failed")
    return GpuInfo()


async def poll_gpu(state: AppState) -> None:
    """Background task. Scrapes read the last values, so a slow driver never slows `/metrics`."""
    while True:
        state.metrics.set_gpu(await probe_gpu_safely(state))
        await asyncio.sleep(state.settings.gpu_poll_interval_s)
