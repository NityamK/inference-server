"""Real weights. torch is imported inside fixtures so collecting the fast tests stays torch-free."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from app.config import Settings

if TYPE_CHECKING:
    from app.models.loader import LoadedModel

pytestmark = pytest.mark.gpu

# Very different lengths, so every batch is padded.
TEXTS = [
    "I love this.",
    "This was a dreadful waste of time, and I would not recommend it to anyone, under any circumstances. "
    * 5,
    "Wonderful!",
    "Terrible.",
    "The acting is superb, the story moving, and I left the cinema happier than I have been in months.",
]
LABELS = ["POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE", "POSITIVE"]


@pytest.fixture(scope="module", params=["fp32", "fp16"])
def model(request: pytest.FixtureRequest) -> "LoadedModel":
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from app.models.loader import load_model

    settings = Settings(
        _env_file=".env.example", device="cuda", dtype=request.param, max_batch_size=8, max_seq_len=512
    )
    return load_model("v1", settings)


def test_weights_have_the_requested_dtype_and_device(model: "LoadedModel") -> None:
    parameter = next(model._model.parameters())
    assert str(parameter.dtype) == {"fp32": "torch.float32", "fp16": "torch.float16"}[model.dtype]
    assert parameter.device.type == "cuda"


def test_labels_in_input_order(model: "LoadedModel") -> None:
    assert [p.label for p in model.predict_batch(TEXTS)] == LABELS


def test_padding_does_not_change_predictions(model: "LoadedModel") -> None:
    batched = model.predict_batch(TEXTS)
    singles = [model.predict_batch([text])[0] for text in TEXTS]
    assert [p.label for p in batched] == [p.label for p in singles]
    assert [p.score for p in batched] == pytest.approx([p.score for p in singles], abs=1e-2)


def test_scores_are_probabilities(model: "LoadedModel") -> None:
    for prediction in model.predict_batch(TEXTS):
        assert type(prediction.score) is float
        assert 0.5 <= prediction.score <= 1.0


def test_empty_batch(model: "LoadedModel") -> None:
    assert model.predict_batch([]) == []


def test_text_beyond_max_seq_len_is_truncated(model: "LoadedModel") -> None:
    assert len(model.predict_batch(["great " * 2000])) == 1


def test_warmup_runs(model: "LoadedModel") -> None:
    for step in model.warmup_steps(8):
        step()


def test_probe_reports_the_gpu(model: "LoadedModel") -> None:
    from app.models.gpu import probe_gpu

    info = probe_gpu()
    assert info.name
    assert info.vram_total_bytes
    assert info.torch_allocated_bytes


async def test_batched_requests_get_their_own_labels(model: "LoadedModel") -> None:
    from app.batching.processor import BatchProcessor

    with ThreadPoolExecutor(1) as executor:
        processor = BatchProcessor(
            version="v1",
            predict_fn=model.predict_batch,
            max_batch_size=8,
            batch_window_ms=5,
            max_queue_size=500,
            request_timeout_ms=10_000,
            drain_timeout_s=5,
            executor=executor,
        )
        processor.start()
        results = await asyncio.gather(*(processor.submit(TEXTS[i % 5], str(i)) for i in range(50)))
        await processor.stop()
    assert [r.label for r in results] == [LABELS[i % 5] for i in range(50)]


def test_close_returns_the_memory() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from app.models.loader import load_model

    settings = Settings(_env_file=".env.example", device="cuda", max_batch_size=8, max_seq_len=512)
    before = torch.cuda.memory_allocated()
    model = load_model("v1", settings)
    for step in model.warmup_steps(8):
        step()
    assert torch.cuda.memory_allocated() > before + 100_000_000
    model.close()
    assert torch.cuda.memory_allocated() <= before + 10_000_000
