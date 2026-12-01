"""Dynamic batching: many callers each wait on a Future while one collector task feeds the model batches."""

import asyncio
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field

import structlog

from app.models.types import Prediction

log = structlog.stdlib.get_logger(__name__)

PredictFn = Callable[[Sequence[str]], list[Prediction]]


class InferenceError(Exception):
    """The model failed on the batch containing this request. The cause is in the batch log line."""


class ProcessorStoppedError(Exception):
    """The processor is not accepting work, or stopped before finishing this request."""


@dataclass(slots=True, eq=False)
class _Item:
    text: str
    request_id: str  # carried explicitly: run_in_executor does not copy contextvars
    future: asyncio.Future[Prediction]
    enqueued_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class _Computed:
    predictions: list[Prediction]
    started_at: float
    compute_s: float


class BatchProcessor:
    """Batches for one model version. Use only from the event loop; `predict_fn` runs on `executor`.

    Invariant: every Future created here is resolved exactly once. A result or exception comes from
    `_dispatch`, a cancellation from the caller, and `_collect` fails whatever is left when it exits.
    """

    def __init__(
        self,
        *,
        version: str,
        predict_fn: PredictFn,
        max_batch_size: int,
        batch_window_ms: float,
        executor: Executor,
    ) -> None:
        self._version = version
        self._predict_fn = predict_fn
        self._max_batch_size = max_batch_size
        self._window_s = batch_window_ms / 1000
        self._executor = executor
        self._queue: asyncio.Queue[_Item | None] = asyncio.Queue()  # None means stop; bounded in Phase 3
        self._accepting = False
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("BatchProcessor can only be started once")
        self._accepting = True
        self._task = asyncio.create_task(self._collect(), name=f"batch-collector-{self._version}")

    async def stop(self) -> None:
        """Reject new work, finish queued work, then return. Safe to call more than once."""
        if self._accepting:
            self._accepting = False
            self._queue.put_nowait(None)  # FIFO: everything already accepted is ahead of it
        if self._task is not None:
            # wait() rather than await: cancelling stop() must not cancel the collector.
            await asyncio.wait({self._task})

    async def submit(self, text: str, request_id: str) -> Prediction:
        [prediction] = await self.submit_many([text], request_id)
        return prediction

    async def submit_many(self, texts: Sequence[str], request_id: str) -> list[Prediction]:
        """Results in the order of `texts`. Fails as a whole if any item fails."""
        # No await between this check and the puts, so nothing can land behind the stop marker.
        if not self._accepting:
            raise ProcessorStoppedError(f"version {self._version} is not accepting requests")
        loop = asyncio.get_running_loop()
        items = [_Item(text, request_id, loop.create_future()) for text in texts]
        for item in items:
            self._queue.put_nowait(item)
        try:
            return await asyncio.gather(*(item.future for item in items))
        finally:
            # After a failure or cancellation, withdraw items that have not run. No-op on done Futures.
            for item in items:
                item.future.cancel()

    async def _collect(self) -> None:
        batch: list[_Item] = []
        try:
            stopping = False
            while not stopping:
                batch.clear()
                stopping = await self._gather(batch)
                await self._dispatch(batch)
        except Exception:
            log.exception("batch_collector_crashed", version=self._version)
            raise
        finally:
            # Normally nothing is left. After a crash or cancellation, nobody may be left waiting.
            self._accepting = False
            while not self._queue.empty():
                if (item := self._queue.get_nowait()) is not None:
                    batch.append(item)
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(ProcessorStoppedError("processor stopped"))

    async def _gather(self, batch: list[_Item]) -> bool:
        """Fill `batch` until it is full or its oldest item has waited one window. True means stop.

        Fills in place, so a cancellation here leaves the items where `_collect` can fail them.
        The window is measured from enqueue: an item that already waited behind a running batch is not
        held for another window next to an idle device.
        """
        while len(batch) < self._max_batch_size:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                if not batch:
                    item = await self._queue.get()
                else:
                    remaining = batch[0].enqueued_at + self._window_s - time.monotonic()
                    if remaining <= 0:
                        return False
                    try:
                        # A timed-out get() leaves the item in the queue, so none is lost here.
                        item = await asyncio.wait_for(self._queue.get(), remaining)
                    except TimeoutError:
                        return False
            if item is None:
                return True
            if not item.future.done():
                batch.append(item)
        return False

    async def _dispatch(self, batch: Sequence[_Item]) -> None:
        live = [item for item in batch if not item.future.done()]  # callers may have left during the window
        if not live:
            return
        request_ids = list(dict.fromkeys(item.request_id for item in live))
        loop = asyncio.get_running_loop()
        try:
            computed = await loop.run_in_executor(self._executor, self._compute, [i.text for i in live])
        except Exception:
            log.exception(
                "batch_failed", version=self._version, batch_size=len(live), request_ids=request_ids
            )
            for item in live:
                if not item.future.done():
                    item.future.set_exception(InferenceError("model inference failed"))
            return

        for item, prediction in zip(live, computed.predictions, strict=True):
            if not item.future.done():  # the caller may have left during compute
                item.future.set_result(prediction)
        log.info(
            "batch_completed",
            version=self._version,
            batch_size=len(live),
            request_ids=request_ids,
            max_queue_wait_ms=round((computed.started_at - live[0].enqueued_at) * 1000, 3),
            compute_ms=round(computed.compute_s * 1000, 3),
        )

    def _compute(self, texts: list[str]) -> _Computed:
        """Runs on the executor. Timed here so that waiting for the executor counts as queue wait."""
        started_at = time.monotonic()
        try:
            predictions = self._predict_fn(texts)
            if len(predictions) != len(texts):
                raise RuntimeError(f"model returned {len(predictions)} results for {len(texts)} inputs")
        except Exception as exc:
            _release_locals(exc)
            raise
        return _Computed(predictions, started_at, time.monotonic() - started_at)


def _release_locals(exc: BaseException) -> None:
    """Drop the locals held by a traceback: they include the failed batch's tensors, and after an
    out-of-memory error the next batch needs that memory. Line numbers survive for logging."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending += [current.__cause__, current.__context__]
