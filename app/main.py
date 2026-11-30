"""Entrypoint: `uvicorn app.main:app`. The only module that wires in torch; tests use `app.factory`."""

from app.config import Settings
from app.factory import create_app
from app.logging_config import configure_logging
from app.models.gpu import probe_gpu
from app.models.loader import load_model

settings = Settings()
configure_logging(settings.log_level)
app = create_app(settings, load_model, probe_gpu)
