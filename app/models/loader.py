import gc
import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import DeviceSetting, DtypeSetting, Settings
from app.models.types import Prediction

_TORCH_DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def resolve_device(setting: DeviceSetting) -> torch.device:
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda but no CUDA device is available")
    return torch.device(setting)


class LoadedModel:
    """Tokenizer + model on one device. Blocking: call only on the inference executor."""

    def __init__(
        self,
        version: str,
        model_id: str,
        model: Any,
        tokenizer: Any,
        device: torch.device,
        dtype: DtypeSetting,
        max_seq_len: int,
    ) -> None:
        self.version = version
        self.model_id = model_id
        self.device = str(device)
        self.dtype = dtype
        self._model = model
        self._tokenizer = tokenizer
        self._torch_device = device
        self._max_seq_len = max_seq_len

    def warmup_steps(self, batch_size: int) -> list[Callable[[], object]]:
        """Forward passes that make loading, not the first users, pay for slow first calls.

        The largest batch surfaces any OOM. It is not enough alone: an unpadded single text and a padded,
        mixed-length batch each have their own slow first call. Separate steps, so that a hot load can let
        other versions' batches run in between.
        """
        long, short = "warmup " * self._max_seq_len, "warmup"
        batches = ([long] * batch_size, [short], [long] + [short] * (batch_size - 1))
        return [partial(self.predict_batch, batch) for batch in batches]

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]:
        """Classify `texts` in one forward pass.

        Contract:
        - `len(result) == len(texts)` and `result[i]` belongs to `texts[i]` (SPEC invariant 3).
        - Empty input returns `[]` (the tokenizer raises on an empty list).
        - Inputs of different lengths: pad to the longest in the batch, truncate at `self._max_seq_len`,
          and pass the attention mask so padding does not change a prediction.
        - No autograd state: run under `torch.inference_mode()`.
        - `score` is a Python float, the softmax probability of the winning label. Compute softmax on
          `logits.float()`: fp16 rounds probabilities coarsely.
        - Results are on the CPU when this returns. CUDA calls only queue work; copying to the CPU is what
          waits for the GPU, so timing taken before the copy would be wrong.
        - Copy once per batch, not per item: each `.item()` on a CUDA tensor is a separate sync.
        """
        if not texts:
            return []
        inputs = self._tokenizer(
            list(texts), padding=True, truncation=True, max_length=self._max_seq_len, return_tensors="pt"
        ).to(self._torch_device)
        with torch.inference_mode():
            probabilities = self._model(**inputs).logits.float().softmax(dim=-1)
            scores, indices = probabilities.max(dim=-1)
            # One transfer for both results; this is the line that waits for the GPU.
            rows = torch.stack((scores, indices.to(scores.dtype)), dim=1).tolist()
        id2label = self._model.config.id2label
        return [Prediction(label=id2label[int(index)], score=score) for score, index in rows]

    def close(self) -> None:
        # Drop the references here rather than `del` the object: callers still hold it.
        self._model = None
        self._tokenizer = None
        gc.collect()  # models contain reference cycles
        if self._torch_device.type == "cuda":
            torch.cuda.empty_cache()  # returns cached blocks to the driver, so other processes see them


def load_model(version: str, settings: Settings) -> LoadedModel:
    model_id = settings.model_ids[version]
    device = resolve_device(settings.device)
    if device.type == "cpu" and settings.dtype == "fp16":
        raise RuntimeError("DTYPE=fp16 requires a GPU, but DEVICE=auto resolved to cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=settings.hf_cache_dir)
    limit = tokenizer.model_max_length  # a huge sentinel when the checkpoint declares none
    if math.isfinite(limit) and settings.max_seq_len > limit:
        raise RuntimeError(f"MAX_SEQ_LEN={settings.max_seq_len} exceeds the limit of {model_id} ({limit})")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        cache_dir=settings.hf_cache_dir,
        # Explicit: transformers v5 defaults to "auto" (the checkpoint's dtype).
        dtype=_TORCH_DTYPES[settings.dtype],
    )
    model.to(device).eval()
    return LoadedModel(
        version=version,
        model_id=model_id,
        model=model,
        tokenizer=tokenizer,
        device=device,
        dtype=settings.dtype,
        max_seq_len=settings.max_seq_len,
    )
