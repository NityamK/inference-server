from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(min_length=1)  # upper bound is configurable, so the route checks it
    version: str = Field(default="latest", min_length=1, max_length=64)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class PredictResponse(BaseModel):
    label: str
    score: float
    version: str
    latency_ms: float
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
    latest: str
    executor_max_workers: int
    max_batch_size: int
    max_seq_len: int
