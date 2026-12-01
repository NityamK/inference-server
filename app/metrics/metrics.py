"""All Prometheus metrics. One registry per app, so tests can build several apps in one process."""

import math
from collections.abc import Callable

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.gc_collector import GCCollector
from prometheus_client.platform_collector import PlatformCollector
from prometheus_client.process_collector import ProcessCollector

from app.models.types import GpuInfo

# A quantile is interpolated inside one bucket, so its error is up to the bucket's width. Dense where this
# service's latencies are; the top must exceed REQUEST_TIMEOUT_MS or slow requests become unmeasurable.
_LATENCY_BUCKETS = (
    0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075,
    0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10,
)  # fmt: skip
_BATCH_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 128)

# Label value for requests rejected before a version was resolved. Never the client's string: every distinct
# value would create new time series.
NO_VERSION = "none"


class VersionMetrics:
    """The metrics of one version, with the label already bound."""

    def __init__(self, metrics: "Metrics", version: str) -> None:
        self._metrics = metrics
        self._version = version
        self.queue_wait = metrics.queue_wait.labels(version)
        self.compute = metrics.compute.labels(version)
        self.batch_size = metrics.batch_size.labels(version)

    def rejected(self, reason: str) -> None:
        self._metrics.rejected.labels(self._version, reason).inc()

    def track_queue_depth(self, depth: Callable[[], int]) -> None:
        # Read at scrape time, so there is no counter that could drift from the real queue.
        self._metrics.queue_depth.labels(self._version).set_function(depth)


class Metrics:
    def __init__(self) -> None:
        self.registry = registry = CollectorRegistry()
        ProcessCollector(registry=registry)
        PlatformCollector(registry=registry)
        GCCollector(registry=registry)

        self.requests = Counter(
            "inference_requests_total",
            "Prediction requests by HTTP status",
            ["version", "status"],
            registry=registry,
        )
        self.duration = Histogram(
            "inference_request_duration_seconds",
            "End-to-end request time",
            ["version"],
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        )
        self.active = Gauge(
            "inference_active_requests", "Prediction requests being handled", registry=registry
        )
        self.queue_wait = Histogram(
            "inference_queue_wait_seconds",
            "Time from enqueue until the batch starts on the inference thread, per item",
            ["version"],
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        )
        self.compute = Histogram(
            "inference_compute_seconds",
            "Tokenization and forward pass, per batch",
            ["version"],
            buckets=_LATENCY_BUCKETS,
            registry=registry,
        )
        self.batch_size = Histogram(
            "inference_batch_size",
            "Items per dispatched batch",
            ["version"],
            buckets=_BATCH_BUCKETS,
            registry=registry,
        )
        self.queue_depth = Gauge(
            "inference_queue_depth", "Items waiting in the queue", ["version"], registry=registry
        )
        self.rejected = Counter(
            "inference_rejected_total",
            "Requests not completed because of load or shutdown",
            ["version", "reason"],
            registry=registry,
        )
        self.model_load_time = Gauge(
            "model_load_time_seconds", "Load plus warmup time", ["version"], registry=registry
        )
        self.model_info = Gauge(
            "model_info",
            "Always 1; describes a loaded version",
            ["version", "model_id", "device", "dtype"],
            registry=registry,
        )
        self.gpu_memory = Gauge("gpu_memory_used_bytes", "VRAM in use on the device", registry=registry)
        self.gpu_utilization = Gauge(
            "gpu_utilization_ratio", "Share of time the GPU was busy", registry=registry
        )
        self.set_gpu(GpuInfo())

    def for_version(self, version: str) -> VersionMetrics:
        return VersionMetrics(self, version)

    def model_loaded(
        self, *, version: str, model_id: str, device: str, dtype: str, load_time_s: float
    ) -> None:
        self.model_load_time.labels(version).set(load_time_s)
        self.model_info.labels(version, model_id, device, dtype).set(1)

    def model_unloaded(self, *, version: str, model_id: str, device: str, dtype: str) -> None:
        """Gauges describe the present, so they go. Counters and histograms are history, so they stay."""
        self.model_load_time.remove(version)
        self.model_info.remove(version, model_id, device, dtype)
        self.queue_depth.remove(version)

    def set_gpu(self, info: GpuInfo) -> None:
        # NaN rather than the last or a zero value: an unknown reading must not look like an idle GPU.
        self.gpu_memory.set(math.nan if info.vram_used_bytes is None else info.vram_used_bytes)
        self.gpu_utilization.set(math.nan if info.utilization_ratio is None else info.utilization_ratio)
