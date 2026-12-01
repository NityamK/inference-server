"""Load for the benchmarks. Configured through env vars, because Locust forks worker processes.

LOAD_MODE=closed    each user sends its next request as soon as the last one returns (default)
LOAD_MODE=open      each user sends BENCH_RPS_PER_USER requests per second, so offered load does not drop
                    when the server slows down (as long as a response takes less than one period)
LOCUST_SHAPE=ramp   10 -> 100 -> 500 users instead of a fixed count
"""

import os
import random

from locust import FastHttpUser, LoadTestShape, constant_throughput, task

_TEXT = (
    "the film is a slow but moving portrait of two people who never quite say what they mean and the "
    "camera stays close enough to notice every small betrayal while the score keeps its distance"
)
_WORDS = _TEXT.split()
# Review-like lengths: mostly short, with a tail. Mixed on purpose, since padding is part of the cost.
_LENGTHS = (8, 15, 25, 40, 60, 90, 150)
_WEIGHTS = (20, 25, 20, 15, 10, 7, 3)


def make_text(rng: random.Random) -> str:
    return " ".join(rng.choices(_WORDS, k=rng.choices(_LENGTHS, _WEIGHTS)[0]))


class PredictUser(FastHttpUser):
    rng = random.Random()
    if os.environ.get("LOAD_MODE") == "open":
        wait_time = constant_throughput(float(os.environ["BENCH_RPS_PER_USER"]))

    @task(int(os.environ.get("SINGLE_WEIGHT", "1")))
    def predict(self) -> None:
        self._post("/predict", {"text": make_text(self.rng)})

    @task(int(os.environ.get("BATCH_WEIGHT", "0")))
    def batch_predict(self) -> None:
        self._post("/batch-predict", {"texts": [make_text(self.rng) for _ in range(4)]})

    def _post(self, path: str, body: dict[str, object]) -> None:
        """Failures get their own stats row. A rejection takes milliseconds, so mixing them in would make an
        overloaded server look fast."""
        with self.client.post(path, json=body, catch_response=True) as response:
            if response.status_code != 200:
                response.request_meta["name"] = f"{path} [{response.status_code}]"
                response.failure(f"status {response.status_code}")


if os.environ.get("LOCUST_SHAPE") == "ramp":

    class Ramp(LoadTestShape):
        stages = ((60, 10), (180, 100), (360, 500))  # (until second, users)

        def tick(self) -> tuple[int, float] | None:
            elapsed = self.get_run_time()
            for until, users in self.stages:
                if elapsed < until:
                    return users, 50
            return None
