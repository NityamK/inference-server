from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from app.config import Settings


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str
    score: float


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """Device snapshot for `/system`. Fields are None when unknown, e.g. no GPU or a failed probe."""

    torch_version: str | None = None
    cuda_version: str | None = None
    name: str | None = None
    torch_allocated_bytes: int | None = None
    torch_reserved_bytes: int | None = None
    vram_used_bytes: int | None = None
    vram_total_bytes: int | None = None
    utilization_ratio: float | None = None


class Predictor(Protocol):
    """A loaded model version. Methods block, so call them on the inference executor only."""

    @property
    def version(self) -> str: ...
    @property
    def model_id(self) -> str: ...
    @property
    def device(self) -> str: ...
    @property
    def dtype(self) -> str: ...

    def warmup_steps(self, batch_size: int) -> Sequence[Callable[[], object]]: ...  # each one blocks
    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]: ...
    def close(self) -> None: ...  # frees device memory; the model is unusable afterwards


ModelLoader = Callable[[str, Settings], Predictor]
GpuProbe = Callable[[], GpuInfo]
