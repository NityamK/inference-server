"""All runtime configuration. Nothing else in the app reads environment variables."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DeviceSetting = Literal["auto", "cuda", "cpu"]
DtypeSetting = Literal["fp32", "fp16"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True, frozen=True)

    # No defaults: which model is served is a deployment decision.
    model_v1_id: str | None = None
    model_v2_id: str | None = None
    # NoDecode: pydantic-settings would otherwise require JSON (`["v1","v2"]`) for list env vars.
    preload_versions: Annotated[tuple[str, ...], NoDecode] = ("v1",)
    default_latest: str = "v1"

    device: DeviceSetting = "auto"
    dtype: DtypeSetting = "fp32"
    hf_home: Path | None = None

    max_batch_size: int = Field(default=32, gt=0)
    batch_window_ms: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    # Loading a version while another serves stalls it for one warmup batch, so this one is smaller.
    hot_load_warmup_batch: int = Field(default=4, gt=0)
    max_explicit_batch: int = Field(default=64, gt=0)
    max_queue_size: int = Field(default=512, gt=0)  # queued texts per version
    request_timeout_ms: float = Field(default=2000.0, gt=0, allow_inf_nan=False)
    max_text_chars: int = Field(default=5000, gt=0)
    max_seq_len: int = Field(default=512, gt=0)

    admin_token: SecretStr | None = Field(default=None, min_length=1)  # unset disables /admin
    gpu_probe_timeout_s: float = Field(default=2.0, gt=0)
    gpu_poll_interval_s: float = Field(default=5.0, gt=0)
    retry_after_s: int = Field(default=1, ge=0)
    # How long /ready reports 503 before the server stops accepting connections on SIGTERM.
    shutdown_delay_s: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    drain_timeout_s: float = Field(default=10.0, ge=0, allow_inf_nan=False)
    log_level: LogLevel = "INFO"

    @field_validator("preload_versions", mode="before")
    @classmethod
    def _split_csv(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(",") if part.strip())
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if not self.preload_versions:
            raise ValueError("PRELOAD_VERSIONS must name at least one version")
        missing = [v for v in self.preload_versions if v not in self.model_ids]
        if missing:
            raise ValueError(f"no model ID configured for preloaded version(s): {', '.join(missing)}")
        if self.default_latest not in self.preload_versions:
            raise ValueError(f"DEFAULT_LATEST={self.default_latest!r} is not in PRELOAD_VERSIONS")
        if self.max_explicit_batch > self.max_queue_size:
            raise ValueError("MAX_EXPLICIT_BATCH must not exceed MAX_QUEUE_SIZE, or large requests never fit")
        if self.device == "cpu" and self.dtype == "fp16":
            raise ValueError("DTYPE=fp16 requires a GPU; use fp32 with DEVICE=cpu")
        return self

    @property
    def model_ids(self) -> dict[str, str]:
        candidates = {"v1": self.model_v1_id, "v2": self.model_v2_id}
        return {version: model_id for version, model_id in candidates.items() if model_id}

    @property
    def hf_cache_dir(self) -> Path | None:
        """Passed to `from_pretrained` explicitly: values in `.env` never reach `os.environ`,
        so huggingface_hub would not see HF_HOME on its own. The hub cache lives in `$HF_HOME/hub`."""
        return self.hf_home / "hub" if self.hf_home else None
