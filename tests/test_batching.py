import asyncio
import gc
import threading
import time
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from structlog.testing import capture_logs

from app.batching.processor import (
    BatchProcessor,
    DeadlineExceededError,
    InferenceError,
    ProcessorStoppedError,
    QueueFullError,
    _Item,
)
from app.models.types import Prediction
from tests.fakes import FakePredictor

LONG_WINDOW_MS = 10_000.0  # a test that waits for this window fails on its own timeout
Make = Callable[..., BatchProcessor]


@pytest.fixture
def executor() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(1, thread_name_prefix="inference") as executor:
        yield executor


@pytest.fixture
async def make(executor: ThreadPoolExecutor, fake: FakePredictor) -> AsyncIterator[Make]:
    made: list[BatchProcessor] = []

    def _make(**overrides: Any) -> BatchProcessor:
        options: dict[str, Any] = {
            "version": "v1",
            "predict_fn": fake.predict_batch,
            "max_batch_size": 4,
            "batch_window_ms": 5.0,
            "max_queue_size": 100,
            "request_timeout_ms": 10_000.0,
            "drain_timeout_s": 5.0,
            "executor": executor,
        }
        processor = BatchProcessor(**(options | overrides))
        processor.start()
        made.append(processor)
        return processor

    yield _make
    for processor in made:
        await asyncio.wait_for(processor.stop(), timeout=5)


async def within[T](awaitable: Awaitable[T], limit_s: float = 2) -> T:
    """Turns a leaked Future into a failure instead of a hung test run."""
    return await asyncio.wait_for(awaitable, limit_s)


def submit(processor: BatchProcessor, text: str) -> asyncio.Task[Prediction]:
    return asyncio.create_task(processor.submit(text, f"id-{text}"))


async def hold_worker(processor: BatchProcessor, fake: FakePredictor) -> asyncio.Task[Prediction]:
    """Occupies the inference thread with one item until `fake.gate` is set."""
    fake.gate = threading.Event()
    task = submit(processor, "held")
    assert await asyncio.to_thread(fake.started.wait, 2)
    return task


async def test_full_batch_dispatches_without_waiting_for_the_window(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=LONG_WINDOW_MS)
    await within(asyncio.gather(*(submit(processor, t) for t in "abcd")))
    assert fake.batches == [["a", "b", "c", "d"]]


async def test_partial_batch_dispatches_when_the_window_expires(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=50)
    first = submit(processor, "a")
    await asyncio.sleep(0.01)
    assert fake.batches == []  # still waiting for company
    second = submit(processor, "b")
    await within(asyncio.gather(first, second))
    assert fake.batches == [["a", "b"]]


async def test_late_arrivals_do_not_extend_the_window(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=60, max_batch_size=100)
    tasks = []
    for i in range(15):
        tasks.append(submit(processor, str(i)))
        await asyncio.sleep(0.01)
    await within(asyncio.gather(*tasks))
    assert len(fake.batches) >= 2


async def test_single_item_is_a_batch_of_one(make: Make, fake: FakePredictor) -> None:
    assert await within(make().submit("solo", "id")) == Prediction("solo", 1.0)
    assert fake.batches == [["solo"]]


async def test_zero_window_still_batches_what_is_already_queued(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=0)
    await within(processor.submit_many(["a", "b", "c"], "id"))
    assert fake.batches == [["a", "b", "c"]]


async def test_backlog_is_batched_and_does_not_wait_another_window(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=200)
    held = await hold_worker(processor, fake)
    queued = [submit(processor, t) for t in "ab"]
    await asyncio.sleep(0.25)  # longer than the window, while the worker is busy
    assert fake.gate is not None
    fake.gate.set()
    await within(held)
    await within(asyncio.gather(*queued), limit_s=0.1)
    assert fake.batches == [["held"], ["a", "b"]]


async def test_submit_many_keeps_order_across_batches(make: Make, fake: FakePredictor) -> None:
    texts = [str(i) for i in range(10)]
    results = await within(make().submit_many(texts, "id"))
    assert [r.label for r in results] == texts
    assert [len(b) for b in fake.batches] == [4, 4, 2]


async def test_submit_many_of_nothing(make: Make, fake: FakePredictor) -> None:
    assert await within(make().submit_many([], "id")) == []
    assert fake.batches == []


async def test_model_error_reaches_every_member_and_the_loop_survives(
    make: Make, fake: FakePredictor
) -> None:
    processor = make()
    fake.error = RuntimeError("boom")
    results = await within(asyncio.gather(*(submit(processor, t) for t in "abcd"), return_exceptions=True))
    assert [type(r) for r in results] == [InferenceError] * 4
    assert len({id(r) for r in results}) == 4  # shared instances would accumulate each other's tracebacks

    fake.error = None
    assert (await within(processor.submit("ok", "id"))).label == "ok"


@pytest.mark.parametrize("returned", [[], [Prediction("x", 1.0)] * 3])
async def test_wrong_result_count_fails_the_whole_batch(make: Make, returned: list[Prediction]) -> None:
    processor = make(predict_fn=lambda texts: returned)
    results = await within(asyncio.gather(*(submit(processor, t) for t in "ab"), return_exceptions=True))
    assert [type(r) for r in results] == [InferenceError] * 2


async def test_failed_batch_does_not_keep_its_tensors_alive(make: Make) -> None:
    class Tensor:
        pass

    refs: list[weakref.ref[Tensor]] = []

    def forward() -> None:
        tensor = Tensor()
        refs.append(weakref.ref(tensor))
        raise ValueError("inner")

    def predict(texts: Sequence[str]) -> list[Prediction]:
        tensor = Tensor()
        refs.append(weakref.ref(tensor))
        try:
            forward()
        except ValueError as exc:
            raise RuntimeError("outer") from exc
        return []

    processor = make(predict_fn=predict)
    gc.disable()  # must be freed by us, not by a lucky collection
    try:
        # The exception is still alive here, as it is while the event loop has yet to handle it
        # and the worker is free to start another version's batch.
        with pytest.raises(RuntimeError, match="outer") as caught:
            processor._compute(["a"])
        assert caught.value.__traceback__ is not None
        assert [ref() for ref in refs] == [None, None]
    finally:
        gc.enable()


async def test_cancelled_items_do_not_use_up_batch_slots(make: Make, fake: FakePredictor) -> None:
    processor = make(max_batch_size=2, batch_window_ms=0)
    held = await hold_worker(processor, fake)
    gone, a, b = (submit(processor, t) for t in ("gone", "a", "b"))
    await asyncio.sleep(0)
    gone.cancel()
    await asyncio.sleep(0)
    assert fake.gate is not None
    fake.gate.set()
    await within(asyncio.gather(held, a, b))
    assert fake.batches == [["held"], ["a", "b"]]


async def test_cancel_during_a_failing_batch_does_not_kill_the_loop(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=LONG_WINDOW_MS, max_batch_size=2)
    fake.gate, fake.error = threading.Event(), RuntimeError("boom")
    gone, stays = submit(processor, "gone"), submit(processor, "stays")
    assert await asyncio.to_thread(fake.started.wait, 2)
    gone.cancel()
    await asyncio.sleep(0)
    fake.gate.set()
    with pytest.raises(InferenceError):
        await within(stays)
    fake.error = None
    assert len(await within(processor.submit_many(["x", "y"], "id"))) == 2


async def test_queued_item_cancelled_by_its_client_is_skipped(make: Make, fake: FakePredictor) -> None:
    processor = make()
    held = await hold_worker(processor, fake)
    gone, stays = submit(processor, "gone"), submit(processor, "stays")
    await asyncio.sleep(0)
    gone.cancel()
    await asyncio.sleep(0)
    assert fake.gate is not None
    fake.gate.set()
    await within(asyncio.gather(held, stays))
    assert fake.batches == [["held"], ["stays"]]


async def test_item_cancelled_during_the_window_is_skipped(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=50)
    gone, stays = submit(processor, "gone"), submit(processor, "stays")
    await asyncio.sleep(0.01)
    gone.cancel()
    await within(stays)
    assert fake.batches == [["stays"]]


async def test_batch_of_only_cancelled_items_is_not_dispatched(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=20)
    gone = submit(processor, "gone")
    await asyncio.sleep(0.005)
    gone.cancel()
    await asyncio.sleep(0.05)
    assert (await within(processor.submit("next", "id"))).label == "next"
    assert fake.batches == [["next"]]


async def test_cancel_during_compute_does_not_disturb_the_rest_of_the_batch(
    make: Make, fake: FakePredictor
) -> None:
    processor = make(batch_window_ms=LONG_WINDOW_MS, max_batch_size=2)
    fake.gate = threading.Event()
    gone, stays = submit(processor, "gone"), submit(processor, "stays")
    assert await asyncio.to_thread(fake.started.wait, 2)
    gone.cancel()
    await asyncio.sleep(0)
    fake.gate.set()
    assert (await within(stays)).label == "stays"
    results = await within(processor.submit_many(["x", "y"], "id"))
    assert [r.label for r in results] == ["x", "y"]


async def test_failed_explicit_batch_withdraws_its_remaining_items(make: Make, fake: FakePredictor) -> None:
    processor = make(max_batch_size=2)
    fake.gate, fake.error = threading.Event(), RuntimeError("boom")
    task = asyncio.create_task(processor.submit_many([str(i) for i in range(6)], "id"))
    assert await asyncio.to_thread(fake.started.wait, 2)
    fake.gate.set()
    with pytest.raises(InferenceError):
        await within(task)
    await within(processor.stop())
    # The second batch may start before the waiter wakes; the third must not.
    assert len(fake.batches) <= 2


async def test_stop_finishes_queued_work_then_rejects(make: Make, fake: FakePredictor) -> None:
    processor = make(batch_window_ms=LONG_WINDOW_MS)
    held_window = [submit(processor, t) for t in "abcdef"]  # one full batch plus a partial one
    await asyncio.sleep(0)
    await within(processor.stop())
    assert [r.label for r in await within(asyncio.gather(*held_window))] == list("abcdef")
    with pytest.raises(ProcessorStoppedError):
        await within(processor.submit("late", "id"))


async def test_submit_while_draining_is_rejected(make: Make, fake: FakePredictor) -> None:
    processor = make()
    held = await hold_worker(processor, fake)
    stopping = asyncio.create_task(processor.stop())
    await asyncio.sleep(0)
    with pytest.raises(ProcessorStoppedError):
        await within(processor.submit("late", "id"))
    assert fake.gate is not None
    fake.gate.set()
    await within(asyncio.gather(held, stopping))


async def test_stop_twice_and_concurrently(make: Make) -> None:
    processor = make()
    await within(asyncio.gather(processor.stop(), processor.stop()))
    await within(processor.stop())


async def test_submit_before_start_is_rejected(executor: ThreadPoolExecutor, fake: FakePredictor) -> None:
    processor = BatchProcessor(
        version="v1",
        predict_fn=fake.predict_batch,
        max_batch_size=4,
        batch_window_ms=5,
        max_queue_size=100,
        request_timeout_ms=1000,
        drain_timeout_s=1,
        executor=executor,
    )
    with pytest.raises(ProcessorStoppedError):
        await within(processor.submit("early", "id"))
    await within(processor.stop())


@pytest.mark.parametrize("phase", ["gathering", "computing"])
async def test_killed_collector_leaves_no_unresolved_futures(
    make: Make, fake: FakePredictor, phase: str
) -> None:
    processor = make(batch_window_ms=LONG_WINDOW_MS, max_batch_size=3 if phase == "gathering" else 2)
    fake.gate = threading.Event()
    tasks = [submit(processor, "a"), submit(processor, "b")]
    if phase == "computing":
        assert await asyncio.to_thread(fake.started.wait, 2)
        tasks.append(submit(processor, "c"))  # still queued
    await asyncio.sleep(0.01)
    assert processor._task is not None
    processor._task.cancel()
    try:
        results = await within(asyncio.gather(*tasks, return_exceptions=True))
        assert {type(r) for r in results} == {ProcessorStoppedError}
        with pytest.raises(ProcessorStoppedError):
            await within(processor.submit("late", "id"))
    finally:
        fake.gate.set()


async def test_shut_down_executor_fails_requests_instead_of_hanging(
    make: Make, executor: ThreadPoolExecutor
) -> None:
    processor = make()
    executor.shutdown()
    with pytest.raises(InferenceError):
        await within(processor.submit("a", "id"))


async def test_batch_log_lists_members_and_timings_but_no_text(make: Make) -> None:
    processor = make(batch_window_ms=LONG_WINDOW_MS)
    with capture_logs() as logs:
        await within(
            asyncio.gather(
                processor.submit("private one", "r1"),
                processor.submit_many(["private two", "private three"], "r2"),
                processor.submit("private four", "r3"),
            )
        )
    [entry] = [e for e in logs if e["event"] == "batch_completed"]
    assert (entry["version"], entry["batch_size"]) == ("v1", 4)
    assert entry["request_ids"] == ["r1", "r2", "r3"]
    assert entry["max_queue_wait_ms"] >= 0
    assert entry["compute_ms"] >= 0
    assert "private" not in str(logs)


async def test_full_queue_rejects_without_enqueueing(make: Make, fake: FakePredictor) -> None:
    processor = make(max_queue_size=3)
    held = await hold_worker(processor, fake)
    queued = [submit(processor, t) for t in "abc"]
    await asyncio.sleep(0)
    with pytest.raises(QueueFullError):
        await within(processor.submit("d", "id"))
    assert fake.gate is not None
    fake.gate.set()
    await within(asyncio.gather(held, *queued))
    assert (await within(processor.submit("e", "id"))).label == "e"  # room again
    assert ["d"] not in fake.batches


async def test_request_is_admitted_or_rejected_whole(make: Make, fake: FakePredictor) -> None:
    processor = make(max_queue_size=3)
    held = await hold_worker(processor, fake)
    queued = submit(processor, "a")
    await asyncio.sleep(0)
    with pytest.raises(QueueFullError):
        await within(processor.submit_many(["x", "y", "z"], "id"))  # two would fit, three do not
    fits = asyncio.create_task(processor.submit_many(["b", "c"], "id"))
    await asyncio.sleep(0)
    assert fake.gate is not None
    fake.gate.set()
    await within(asyncio.gather(held, queued, fits))
    assert fake.batches == [["held"], ["a", "b", "c"]]


async def test_stop_works_when_the_queue_is_full(make: Make, fake: FakePredictor) -> None:
    processor = make(max_queue_size=2)
    held = await hold_worker(processor, fake)
    queued = [submit(processor, t) for t in "ab"]
    await asyncio.sleep(0)
    stopping = asyncio.create_task(processor.stop())
    await asyncio.sleep(0)
    assert fake.gate is not None
    fake.gate.set()
    await within(stopping)
    assert [p.label for p in await within(asyncio.gather(held, *queued))] == ["held", "a", "b"]


async def test_expired_request_never_reaches_the_model(make: Make, fake: FakePredictor) -> None:
    processor = make(request_timeout_ms=50)
    held = await hold_worker(processor, fake)
    with pytest.raises(DeadlineExceededError):
        await within(processor.submit("expired", "id"))
    with pytest.raises(DeadlineExceededError):
        await within(held)  # also late, but already on the worker
    assert fake.gate is not None
    fake.gate.set()
    assert (await within(processor.submit("next", "id"))).label == "next"
    assert fake.batches == [["held"], ["next"]]


async def test_collector_drops_an_expired_item_before_its_timer_fires(
    make: Make, fake: FakePredictor
) -> None:
    processor = make()
    expired = _Item("old", "id", asyncio.get_running_loop().create_future(), deadline=time.monotonic())
    processor._queue.put_nowait(expired)
    with pytest.raises(DeadlineExceededError):
        await within(expired.future)
    assert (await within(processor.submit("next", "id"))).label == "next"
    assert fake.batches == [["next"]]


async def test_explicit_batch_times_out_whole_and_withdraws_unstarted_items(
    make: Make, fake: FakePredictor
) -> None:
    processor = make(request_timeout_ms=100, max_batch_size=2)
    fake.gate = threading.Event()
    with pytest.raises(DeadlineExceededError):
        await within(processor.submit_many(["a", "b", "c", "d"], "id"))
    fake.gate.set()
    await within(processor.stop())
    assert fake.batches == [["a", "b"]]


@pytest.mark.parametrize("drain", [True, False])
async def test_stop_fails_what_it_cannot_finish(make: Make, fake: FakePredictor, drain: bool) -> None:
    processor = make(drain_timeout_s=0.1 if drain else 60)
    held = await hold_worker(processor, fake)
    queued = [submit(processor, t) for t in "ab"]
    await asyncio.sleep(0)
    started = time.monotonic()
    await within(processor.stop(drain=drain))
    assert (time.monotonic() - started >= 0.1) is drain
    results = await within(asyncio.gather(held, *queued, return_exceptions=True))
    assert [type(r) for r in results] == [ProcessorStoppedError] * 3
    assert fake.gate is not None
    fake.gate.set()
    assert fake.batches == [["held"]]
