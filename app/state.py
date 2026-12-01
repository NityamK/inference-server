from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import cast

from fastapi import Request

from app.config import Settings
from app.metrics.metrics import Metrics
from app.models.registry import ModelRegistry
from app.models.types import GpuProbe

# One worker per device: GPU calls serialize anyway, so throughput comes from batching, not threads.
INFERENCE_WORKERS = 1


@dataclass
class AppState:
    settings: Settings
    executor: ThreadPoolExecutor
    # Separate thread, so a hung driver call cannot delay inference or shutdown.
    diagnostics: ThreadPoolExecutor
    gpu_probe: GpuProbe
    registry: ModelRegistry
    metrics: Metrics
    ready: bool = False  # models are loaded and the server can answer predictions
    # Shutting down: /ready reports it so that load balancers leave, but predictions are still served.
    draining: bool = False


def get_state(request: Request) -> AppState:
    return cast(AppState, request.app.state.inference)
