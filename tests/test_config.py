from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here


def test_preload_versions_parses_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_V1_ID", "org/a")
    monkeypatch.setenv("MODEL_V2_ID", "org/b")
    monkeypatch.setenv("PRELOAD_VERSIONS", "v1, v2,")
    settings = Settings()
    assert settings.preload_versions == ("v1", "v2")
    assert settings.model_ids == {"v1": "org/a", "v2": "org/b"}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_v1_id": None}, "no model ID configured"),
        ({"preload_versions": "v1,v2"}, "no model ID configured.*v2"),
        ({"preload_versions": ","}, "at least one version"),
        ({"default_latest": "v2"}, "not in PRELOAD_VERSIONS"),
        ({"device": "cpu", "dtype": "fp16"}, "requires a GPU"),
        ({"max_explicit_batch": 64, "max_queue_size": 63}, "must not exceed MAX_QUEUE_SIZE"),
        ({"max_batch_size": 0}, "greater than 0"),
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(**{"model_v1_id": "org/a", **overrides})  # type: ignore[arg-type]


def test_hf_cache_dir_follows_hf_home() -> None:
    assert Settings(model_v1_id="org/a").hf_cache_dir is None
    assert Settings(model_v1_id="org/a", hf_home=Path("/w")).hf_cache_dir == Path("/w/hub")
