"""A real uvicorn server with the fake model, for tests that need an actual process to signal."""

import sys

import uvicorn

from app.config import Settings
from app.factory import create_app
from app.models.types import GpuInfo
from tests.fakes import FakePredictor


def main() -> None:
    port, shutdown_delay_s, drain_timeout_s, model_delay_s = (float(arg) for arg in sys.argv[1:])
    settings = Settings(
        _env_file=None,
        model_v1_id="fake/v1",
        preload_versions=("v1",),
        default_latest="v1",
        device="cpu",
        max_batch_size=4,
        shutdown_delay_s=shutdown_delay_s,
        drain_timeout_s=drain_timeout_s,
    )
    fake = FakePredictor(delay_s=model_delay_s)
    app = create_app(settings, lambda version, _: fake, lambda: GpuInfo())
    uvicorn.run(app, port=int(port), log_level="warning")


if __name__ == "__main__":
    main()
