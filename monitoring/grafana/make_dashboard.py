"""Writes dashboards/inference.json. Edit and rerun this instead of editing the JSON."""

import json
from pathlib import Path
from typing import Any

DS = {"type": "prometheus", "uid": "prometheus"}
W = "[$__rate_interval]"


def targets(*pairs: tuple[str, str], **extra: Any) -> list[dict[str, Any]]:
    return [
        {"refId": chr(65 + i), "datasource": DS, "expr": expr, "legendFormat": legend, **extra}
        for i, (expr, legend) in enumerate(pairs)
    ]


def panel(
    title: str, unit: str, tgts: list[dict[str, Any]], *, stack: bool = False, description: str = ""
) -> dict[str, Any]:
    custom = {"lineWidth": 2, "fillOpacity": 25 if stack else 5, "showPoints": "never"}
    if stack:
        custom["stacking"] = {"mode": "normal", "group": "A"}
    return {
        "type": "timeseries",
        "title": title,
        "description": description,
        "datasource": DS,
        "fieldConfig": {"defaults": {"unit": unit, "min": 0, "custom": custom}, "overrides": []},
        "options": {"tooltip": {"mode": "multi"}, "legend": {"displayMode": "list", "placement": "bottom"}},
        "targets": tgts,
    }


def quantile(q: float, metric: str) -> str:
    return f"histogram_quantile({q}, sum by (le, version) (rate({metric}_bucket{W})))"


def mean(metric: str) -> str:
    return f"sum by (version) (rate({metric}_sum{W})) / sum by (version) (rate({metric}_count{W}))"


DURATION = "inference_request_duration_seconds"
panels = [
    panel(
        "Requests per second",
        "reqps",
        targets((f"sum by (version, status) (rate(inference_requests_total{W}))", "{{version}} {{status}}")),
    ),
    panel(
        "End-to-end latency",
        "s",
        targets(*((quantile(q, DURATION), f"{{{{version}}}} p{q * 100:g}") for q in (0.5, 0.95, 0.99))),
        description="Interpolated from histogram buckets: the error is up to one bucket's width.",
    ),
    panel(
        "Mean latency: queue wait vs compute",
        "s",
        targets(
            (mean("inference_queue_wait_seconds"), "{{version}} queue wait"),
            (mean("inference_compute_seconds"), "{{version}} compute"),
        ),
        stack=True,
        description="Stacked means. Means add up and quantiles do not, so only means are stacked. "
        "Queue wait is averaged per item and compute per batch.",
    ),
    panel(
        "p99: queue wait vs compute",
        "s",
        targets(
            (quantile(0.99, "inference_queue_wait_seconds"), "{{version}} queue wait p99"),
            (quantile(0.99, "inference_compute_seconds"), "{{version}} compute p99"),
        ),
    ),
    {
        "type": "heatmap",
        "title": "Batch size",
        "datasource": DS,
        "options": {"calculate": False, "color": {"mode": "scheme", "scheme": "Blues"}},
        "targets": targets(
            (f"sum by (le) (increase(inference_batch_size_bucket{W}))", "{{le}}"), format="heatmap"
        ),
    },
    panel(
        "Queue depth and active requests",
        "short",
        targets(
            ("sum by (version) (inference_queue_depth)", "{{version}} queued"),
            ("sum(inference_active_requests)", "active"),
        ),
    ),
    panel(
        "Rejections per second",
        "reqps",
        targets((f"sum by (version, reason) (rate(inference_rejected_total{W}))", "{{version}} {{reason}}")),
    ),
    panel("GPU memory", "bytes", targets(("gpu_memory_used_bytes", "used"))),
    panel("GPU utilization", "percentunit", targets(("gpu_utilization_ratio", "busy"))),
    panel("Server instances", "short", targets(('sum(up{job="inference-server"})', "up"))),
]
for i, p in enumerate(panels):
    p["id"] = i + 1
    p["gridPos"] = {"h": 8, "w": 12, "x": 12 * (i % 2), "y": 8 * (i // 2)}

dashboard = {
    "uid": "inference",
    "title": "Inference server",
    "schemaVersion": 39,
    "refresh": "5s",
    "time": {"from": "now-15m", "to": "now"},
    "panels": panels,
}
out = Path(__file__).parent / "dashboards" / "inference.json"
out.write_text(json.dumps(dashboard, indent=2) + "\n")
