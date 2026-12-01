import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest
from httpx import AsyncClient

from app.batching.processor import BatchProcessor
from tests.fakes import FakePredictor


@pytest.mark.parametrize("n", [50, 500])
async def test_every_caller_gets_its_own_answer(fake: FakePredictor, n: int) -> None:
    fake.delay_s = 0.001
    with ThreadPoolExecutor(1) as executor:
        processor = BatchProcessor(
            version="v1",
            predict_fn=fake.predict_batch,
            max_batch_size=32,
            batch_window_ms=5,
            max_queue_size=500,
            request_timeout_ms=10_000,
            drain_timeout_s=5,
            executor=executor,
        )
        processor.start()

        async def call(i: int) -> str:
            await asyncio.sleep((i % 7) / 1000)  # staggered, so batches mix callers
            return (await processor.submit(f"t{i}", f"id-{i}")).label

        labels = await asyncio.wait_for(asyncio.gather(*(call(i) for i in range(n))), timeout=10)
        await processor.stop()

    assert labels == [f"t{i}" for i in range(n)]
    assert Counter(t for b in fake.batches for t in b) == Counter(labels)  # each ran exactly once
    assert max(map(len, fake.batches)) <= 32
    assert len(fake.batches) < n / 2  # batching actually happened


async def test_500_concurrent_http_requests(client: AsyncClient, fake: FakePredictor) -> None:
    fake.delay_s = 0.001
    responses = await asyncio.wait_for(
        asyncio.gather(*(client.post("/predict", json={"text": f"t{i}"}) for i in range(500))), timeout=20
    )
    assert {r.status_code for r in responses} == {200}
    assert [r.json()["label"] for r in responses] == [f"t{i}" for i in range(500)]
    assert max(map(len, fake.batches)) <= 8  # MAX_BATCH_SIZE in the settings fixture
