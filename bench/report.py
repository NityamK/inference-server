"""Turns results/ into plots (docs/img/) and the tables between the markers in README.md.

    uv run python -m bench.report

Every number comes from a file in results/. An experiment without results is written as TBD.
"""

import csv
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "img"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update(
    {
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
    }
)  # fmt: skip


@dataclass
class Result:
    path: Path
    config: dict[str, Any]
    ok: dict[str, str]  # the successful-requests row of locust_stats.csv
    failed: int
    total: int

    @property
    def name(self) -> str:
        return str(self.config["config"])

    @property
    def rps(self) -> float:
        return float(self.ok["Requests/s"])

    def percentile(self, p: str) -> float:
        return float(self.ok[p])

    def delta(self, metric: str) -> float:
        before, after = (
            prometheus_sum((self.path / f"metrics_{when}.prom").read_text(), metric)
            for when in ("before", "after")
        )
        return after - before

    @property
    def mean_batch(self) -> float:
        return self.delta("inference_batch_size_sum") / self.delta("inference_batch_size_count")

    @property
    def compute_ms_per_item(self) -> float:
        return 1000 * self.delta("inference_compute_seconds_sum") / self.delta("inference_batch_size_sum")

    @property
    def queue_wait_ms(self) -> float:
        wait, count = (self.delta(f"inference_queue_wait_seconds_{s}") for s in ("sum", "count"))
        return 1000 * wait / count

    @property
    def compute_ms(self) -> float:
        compute, count = (self.delta(f"inference_compute_seconds_{s}") for s in ("sum", "count"))
        return 1000 * compute / count


def prometheus_sum(text: str, metric: str) -> float:
    return sum(float(v) for v in re.findall(rf"^{metric}(?:\{{.*\}})? (\S+)$", text, flags=re.M))


def load(suffix: str) -> Result | None:
    """The newest run, so a rerun on a later day replaces an earlier one."""
    runs = sorted(RESULTS.glob(f"*-{suffix}/config.json"))
    if not runs:
        return None
    path = runs[-1].parent
    with (path / "locust_stats.csv").open() as f:
        rows = {row["Name"]: row for row in csv.DictReader(f)}
    total = rows["Aggregated"]
    return Result(
        path,
        json.loads(runs[-1].read_text()),
        rows["/predict"],
        int(total["Failure Count"]),
        int(total["Request Count"]),
    )


def load_all(exp: str, names: list[str]) -> list[Result] | None:
    """All or nothing: half an experiment is not a comparison."""
    runs = [load(f"{exp}-{name}") for name in names]
    return [run for run in runs if run] if all(runs) else None


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def save(fig: Figure, name: str) -> str:
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMAGES / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)
    return f"![{name}](docs/img/{name}.png)"


def bars(ax: Axes, labels: list[str], values: list[float], title: str, fmt: str) -> None:
    drawn = ax.bar(labels, values, width=0.55, color=BLUE)
    ax.bar_label(drawn, labels=[format(v, fmt) for v in values], padding=3, color=INK)
    ax.set_title(title)
    ax.margins(y=0.15)
    ax.tick_params(axis="x", length=0)


def basic(run: Result) -> list[str]:
    return [f"{run.rps:.0f}", *(f"{run.percentile(p):.0f}" for p in ("50%", "95%", "99%"))]


BASIC = ["req/s", "p50 ms", "p95 ms", "p99 ms"]


def e1() -> str | None:
    runs = load_all("E1", ["off", "on"])
    if not runs:
        return None
    off, on = runs
    labels = ["batching off", "batching on"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    bars(axes[0], labels, [r.rps for r in runs], "Throughput (req/s)", ".0f")
    bars(axes[1], labels, [r.percentile("99%") for r in runs], "p99 latency (ms)", ".0f")
    rows = [
        [label, *basic(r), f"{r.mean_batch:.1f}", f"{r.compute_ms_per_item:.2f}", cores(r)]
        for label, r in zip(labels, runs, strict=True)
    ]
    return "\n\n".join(
        [
            f"Closed loop, {on.config['users']} users. Batching changed throughput by "
            f"**{on.rps / off.rps:.2f}x**, p99 from {off.percentile('99%'):.0f} ms to "
            f"{on.percentile('99%'):.0f} ms.",
            table(["", *BASIC, "mean batch", "compute ms/item", "server CPU cores"], rows),
            save(fig, "e1_batching"),
        ]
    )


def cores(run: Result) -> str:
    return f"{run.config['server_process_cpu_cores']:.2f}"


def e2() -> str | None:
    windows = [0, 2, 5, 10, 25, 50]
    runs = load_all("E2", [f"window{w}" for w in windows])
    if not runs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for p, color in (("50%", BLUE), ("99%", ORANGE)):
        values = [r.percentile(p) for r in runs]
        axes[0].plot(windows, values, marker="o", color=color, label=f"p{p[:-1]}")
        axes[0].annotate(f"p{p[:-1]}", (windows[-1], values[-1]), (6, -3), textcoords="offset points")
    axes[0].legend()
    axes[0].set_title("Latency (ms)")
    axes[1].plot(windows, [r.compute_ms_per_item for r in runs], marker="o", color=BLUE)
    axes[1].set_title("Compute per item (ms)")
    for ax in axes:
        ax.set_xlabel("batch window (ms)")
        ax.set_ylim(bottom=0)
    rows = [
        [str(w), *basic(r), f"{r.mean_batch:.1f}", f"{r.queue_wait_ms:.1f}", f"{r.compute_ms_per_item:.2f}"]
        for w, r in zip(windows, runs, strict=True)
    ]
    return "\n\n".join(
        [
            f"Open loop, {runs[0].config['users']} req/s offered: only latency and cost per item can move.",
            table(["window ms", *BASIC, "mean batch", "queue wait ms", "compute ms/item"], rows),
            save(fig, "e2_window"),
        ]
    )


def e3() -> str | None:
    names = ["cpu-fp32", "gpu-fp32", "gpu-fp16"]
    runs = load_all("E3", names)
    if not runs:
        return None
    labels = [n.replace("-", " ").upper().replace("FP", "fp") for n in names]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars(ax, labels, [r.rps for r in runs], "Throughput (req/s)", ".0f")
    rows = [
        [label, *basic(r), f"{r.mean_batch:.1f}", f"{r.compute_ms_per_item:.2f}", cores(r)]
        for label, r in zip(labels, runs, strict=True)
    ]
    return "\n\n".join(
        [
            f"Closed loop, {runs[0].config['users']} users, batching on.",
            table(["", *BASIC, "mean batch", "compute ms/item", "server CPU cores"], rows),
            save(fig, "e3_device"),
        ]
    )


def history(run: Result) -> pd.DataFrame:
    frame = pd.read_csv(run.path / "locust_stats_history.csv")
    frame["t"] = frame["Timestamp"] - frame["Timestamp"].min()
    return frame


def e4() -> str | None:
    runs = load_all("E4", ["shed", "no-shed"])
    if not runs:
        return None
    labels = ["shedding on", "shedding off"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    rows = []
    for run, label, color in zip(runs, labels, (BLUE, ORANGE), strict=True):
        frame = history(run)
        ok = frame[frame["Name"] == "/predict"]
        p99 = pd.to_numeric(ok["99%"], errors="coerce") / 1000
        axes[0].plot(ok["t"], p99, color=color, label=label)
        total = frame[frame["Name"] == "Aggregated"]
        ratio = 100 * total["Failures/s"] / total["Requests/s"].replace(0, float("nan"))
        axes[1].plot(total["t"], ratio, color=color, label=label)
        rows.append([label, *basic(run), f"{100 * run.failed / run.total:.1f}%", cores(run)])
    for ax, title in zip(axes, ("p99 of successful requests (s)", "Failed requests (%)"), strict=True):
        ax.set_title(title)
        ax.set_xlabel("seconds")
        ax.set_ylim(bottom=0)
        ax.legend()
    offered = runs[0].config["users"] * float(runs[0].config["load_env"]["BENCH_RPS_PER_USER"])
    return "\n\n".join(
        [
            f"Open loop, {offered:.0f} req/s offered: twice the E1 throughput with batching. Latency is of "
            "successful requests only and includes the ramp-up.",
            table(["", *BASIC, "failed", "server CPU cores"], rows),
            save(fig, "e4_overload"),
        ]
    )


def e5() -> str | None:
    run = load("E5-hpa")
    if run is None:
        return None
    replicas = pd.read_csv(run.path / "replicas.csv")
    requests = history(run)
    requests = requests[requests["Name"] == "/predict"]
    t = replicas["timestamp"] - requests["Timestamp"].min()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].step(t, replicas["ready_replicas"], where="post", color=BLUE)
    axes[0].set_title("Ready pods")
    axes[1].plot(requests["t"], pd.to_numeric(requests["99%"], errors="coerce"), color=BLUE)
    axes[1].set_title("p99 of successful requests (ms)")
    for ax in axes:
        ax.set_xlabel("seconds")
        ax.set_ylim(bottom=0)
    ready = replicas["ready_replicas"]
    return "\n\n".join(
        [
            "Ramp of 10, 100 and 500 users against CPU pods. Latency is over the whole ramp.",
            table(
                ["", *BASIC, "failed", "first pods", "most pods"],
                [
                    [
                        "HPA",
                        *basic(run),
                        f"{100 * run.failed / run.total:.1f}%",
                        f"{ready.iloc[0]:.0f}",
                        f"{ready.max():.0f}",
                    ]
                ],
            ),
            save(fig, "e5_hpa"),
        ]
    )


SECTIONS: list[tuple[str, Callable[[], str | None]]] = [
    ("E1: batching off vs on", e1),
    ("E2: batch window", e2),
    ("E3: device and precision", e3),
    ("E4: 2x overload, load shedding on vs off", e4),
    ("E5: Kubernetes autoscaling", e5),
]


def main() -> None:
    parts = [f"### {title}\n\n{section() or 'TBD (not measured yet)'}" for title, section in SECTIONS]
    text = README.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"README.md needs the markers {START} and {END}")
    head, rest = text.split(START)
    _, tail = rest.split(END)
    README.write_text(f"{head}{START}\n\n" + "\n\n".join(parts) + f"\n\n{END}{tail}")


if __name__ == "__main__":
    main()
