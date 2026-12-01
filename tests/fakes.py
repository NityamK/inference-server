import threading
from collections.abc import Callable, Sequence

from app.models.types import Prediction


class FakePredictor:
    """Echo model: the label is the input text, so a misrouted result is visible.

    Runs on the inference thread. `gate`, when set, holds predictions until the test releases it.
    """

    def __init__(
        self,
        version: str = "v1",
        delay_s: float = 0.0,
        error: Exception | None = None,
        gate: threading.Event | None = None,
    ) -> None:
        self.version = version
        self.model_id = f"fake/{version}"
        self.device = "cpu"
        self.dtype = "fp32"
        self.delay_s = delay_s
        self.error = error
        self.gate = gate
        self.started = threading.Event()
        self.warmed_up = False
        self.warmup_batch_sizes: list[int] = []
        self.closed = False
        self.threads: list[str] = []
        self.batches: list[list[str]] = []

    def warmup_steps(self, batch_size: int) -> list[Callable[[], object]]:
        self.warmup_batch_sizes.append(batch_size)

        def step() -> None:
            self.threads.append(threading.current_thread().name)
            self.warmed_up = True

        return [step]

    def close(self) -> None:
        self.threads.append(threading.current_thread().name)
        self.closed = True

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]:
        self.threads.append(threading.current_thread().name)
        self.batches.append(list(texts))
        if self.closed:
            raise RuntimeError("predict on a closed model")
        self.started.set()
        if self.gate is not None and not self.gate.wait(timeout=5):
            raise TimeoutError("test never released the gate")
        if self.delay_s:
            threading.Event().wait(self.delay_s)  # simulates blocking compute on the worker thread
        if self.error is not None:
            raise self.error
        return [Prediction(label=text, score=1.0) for text in texts]
