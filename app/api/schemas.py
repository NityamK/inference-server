from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, FailFast, Field


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


# Upper bounds (characters, number of texts) are configurable, so the routes check them.
Text = Annotated[str, Field(min_length=1), AfterValidator(_not_blank)]
Version = Annotated[str, Field(min_length=1, max_length=64)]


class PredictRequest(BaseModel):
    text: Text
    version: Version = "latest"


class PredictResponse(BaseModel):
    label: str
    score: float
    version: str
    latency_ms: float
    request_id: str


class BatchPredictRequest(BaseModel):
    # FailFast: otherwise every bad element adds an error to the 422 body.
    texts: Annotated[list[Text], Field(min_length=1), FailFast()]
    version: Version = "latest"


class BatchItem(BaseModel):
    label: str
    score: float


class BatchPredictResponse(BaseModel):
    results: list[BatchItem]
    batch_size: int  # number of texts in this request, which may span several model batches
    latency_ms: float
    version: str
    request_id: str


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    models_loaded: list[str]


class ModelSummary(BaseModel):
    version: str
    model_id: str
    device: str
    dtype: str


class ModelDetail(ModelSummary):
    loaded_at: datetime
    load_time_s: float
    request_count: int
    error_count: int
    in_flight: int


class ModelsResponse(BaseModel):
    latest: str | None
    models: list[ModelDetail]


class VersionRequest(BaseModel):
    version: Version


class GpuSummary(BaseModel):
    name: str | None
    torch_allocated_bytes: int | None
    torch_reserved_bytes: int | None
    vram_used_bytes: int | None
    vram_total_bytes: int | None
    utilization_ratio: float | None


class SystemResponse(BaseModel):
    device_setting: str
    dtype_setting: str
    torch_version: str | None
    cuda_version: str | None
    gpu: GpuSummary
    models: list[ModelSummary]
    latest: str | None
    executor_max_workers: int
    max_batch_size: int
    batch_window_ms: float
    max_seq_len: int
    max_queue_size: int
    request_timeout_ms: float
