from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import cast

from fastapi import Request

from app.batching.processor import BatchProcessor
from app.config import Settings
from app.models.types import GpuProbe, Predictor

# One worker per device: GPU calls serialize anyway, so throughput comes from batching, not threads.
INFERENCE_WORKERS = 1


@dataclass(frozen=True, slots=True)
class ServedModel:
    """One version and its own queue. Versions never share a batch, so each can be drained alone."""

    predictor: Predictor
    processor: BatchProcessor


@dataclass
class AppState:
    settings: Settings
    executor: ThreadPoolExecutor
    # Separate thread, so a hung driver call cannot delay inference or shutdown.
    diagnostics: ThreadPoolExecutor
    gpu_probe: GpuProbe
    models: dict[str, ServedModel] = field(default_factory=dict)  # filled at startup, then read-only
    ready: bool = False  # models are loaded and the server can answer predictions
    # Shutting down: /ready reports it so that load balancers leave, but predictions are still served.
    draining: bool = False

    def resolve(self, version: str) -> ServedModel | None:
        return self.models.get(self.settings.default_latest if version == "latest" else version)


def get_state(request: Request) -> AppState:
    return cast(AppState, request.app.state.inference)
