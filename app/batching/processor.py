"""Dynamic batching: many callers each wait on a Future while one collector task feeds the model batches."""

import asyncio
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field

import structlog

from app.metrics.metrics import Metrics, VersionMetrics
from app.models.types import Prediction

log = structlog.stdlib.get_logger(__name__)

PredictFn = Callable[[Sequence[str]], list[Prediction]]


class InferenceError(Exception):
    """The model failed on the batch containing this request. The cause is in the batch log line."""


class QueueFullError(Exception):
    """Accepting this request would exceed the queue bound. Raised before anything is enqueued."""


class DeadlineExceededError(Exception):
    """The request's time limit passed before its results were ready."""


class ProcessorStoppedError(Exception):
    """The processor is not accepting work, or stopped before finishing this request."""


@dataclass(slots=True, eq=False)
class _Item:
    text: str
    request_id: str  # carried explicitly: run_in_executor does not copy contextvars
    future: asyncio.Future[Prediction]
    deadline: float  # time.monotonic()
    enqueued_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True, slots=True)
class _Computed:
    predictions: list[Prediction]
    started_at: float
    compute_s: float


class BatchProcessor:
    """Batches for one model version. Use only from the event loop; `predict_fn` runs on `executor`.

    Invariant: every Future created here is resolved exactly once: by `_dispatch` with a result or exception,
    by `_is_live` with a deadline error, by its caller with a cancellation (which is how a timed-out wait
    ends), or by `_collect`, which fails whatever is left when it exits.
    """

    def __init__(
        self,
        *,
        version: str,
        predict_fn: PredictFn,
        max_batch_size: int,
        batch_window_ms: float,
        max_queue_size: int,
        request_timeout_ms: float,
        drain_timeout_s: float,
        executor: Executor,
        metrics: VersionMetrics | None = None,
    ) -> None:
        self._version = version
        self._predict_fn = predict_fn
        self._max_batch_size = max_batch_size
        self._window_s = batch_window_ms / 1000
        self._max_queue_size = max_queue_size
        self._timeout_s = request_timeout_ms / 1000
        self._drain_timeout_s = drain_timeout_s
        self._executor = executor
        # None means stop. The extra slot is for it: stopping must work when the queue is full.
        self._queue: asyncio.Queue[_Item | None] = asyncio.Queue(max_queue_size + 1)
        self._metrics = metrics or Metrics().for_version(version)
        self._metrics.track_queue_depth(self._queue.qsize)
        self._accepting = False
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("BatchProcessor can only be started once")
        self._accepting = True
        self._task = asyncio.create_task(self._collect(), name=f"batch-collector-{self._version}")

    @property
    def accepting(self) -> bool:
        return self._accepting

    async def stop(self, *, drain: bool = True) -> None:
        """Reject new work, finish queued work, then return. Safe to call more than once.

        Work still unfinished after the drain timeout, or at once when `drain` is false, fails with
        `ProcessorStoppedError`. A forward pass that is already running cannot be interrupted: its result
        is discarded, and the executor thread stays busy until it returns.
        """
        if self._accepting:
            self._accepting = False
            self._queue.put_nowait(None)  # FIFO: everything already accepted is ahead of it
        if self._task is not None:
            # wait() rather than await: cancelling stop() must not cancel the collector.
            _, pending = await asyncio.wait({self._task}, timeout=self._drain_timeout_s if drain else 0)
            if pending:
                log.warning("batch_drain_aborted", version=self._version, queued=self._queue.qsize())
                self._task.cancel()  # its `finally` fails whatever is left
                await asyncio.wait({self._task})

    async def submit(self, text: str, request_id: str) -> Prediction:
        [prediction] = await self.submit_many([text], request_id)
        return prediction

    async def submit_many(self, texts: Sequence[str], request_id: str) -> list[Prediction]:
        """Results in the order of `texts`. Admitted or rejected as a whole; fails as a whole."""
        # No await between these checks and the puts: nothing can land behind the stop marker, and the
        # queue cannot fill up halfway through a request.
        if not self._accepting:
            self._metrics.rejected("stopped")
            raise ProcessorStoppedError(f"version {self._version} is not accepting requests")
        # Cancelled and expired items still count until the collector reaches and drops them.
        if self._queue.qsize() + len(texts) > self._max_queue_size:
            self._metrics.rejected("queue_full")
            raise QueueFullError(f"version {self._version} has {self._queue.qsize()} queued items")
        loop = asyncio.get_running_loop()
        deadline = time.monotonic() + self._timeout_s
        items = [_Item(text, request_id, loop.create_future(), deadline) for text in texts]
        for item in items:
            self._queue.put_nowait(item)
        try:
            async with asyncio.timeout(self._timeout_s):
                return await asyncio.gather(*(item.future for item in items))
        except (TimeoutError, DeadlineExceededError):
            self._metrics.rejected("deadline")
            raise DeadlineExceededError(f"no result within {self._timeout_s} s") from None
        except ProcessorStoppedError:
            self._metrics.rejected("stopped")
            raise
        finally:
            # After a failure, timeout or cancellation, withdraw items not yet run. No-op if done.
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
            if _is_live(item):
                batch.append(item)
        return False

    async def _dispatch(self, batch: Sequence[_Item]) -> None:
        live = [item for item in batch if _is_live(item)]  # callers may have left during the window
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

        self._metrics.batch_size.observe(len(live))
        self._metrics.compute.observe(computed.compute_s)
        for item in live:
            self._metrics.queue_wait.observe(computed.started_at - item.enqueued_at)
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
            release_locals(exc)
            raise
        return _Computed(predictions, started_at, time.monotonic() - started_at)


def _is_live(item: _Item) -> bool:
    """False if nobody wants the result any more. The deadline is checked here as well as by the waiter's
    timer, because on a busy loop the collector can run before a timer that is already due."""
    if item.future.done():
        return False
    if time.monotonic() >= item.deadline:
        item.future.set_exception(DeadlineExceededError("deadline passed while queued"))
        return False
    return True


def release_locals(exc: BaseException) -> None:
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
