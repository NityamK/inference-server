"""Runs the SPEC 3.6 experiments: one server process and one Locust run per configuration.

    uv run python -m bench.run_matrix E1 E2 E3 E4      # needs a clean git tree and a free port 8000
    uv run python -m bench.run_matrix smoke            # seconds, dirty tree allowed, not a result

Writes results/<date>-<exp>-<config>/ with Locust CSVs, config.json, system.json, metrics_*.prom, gpu.csv.
E4 takes its saturation throughput from this machine's latest E1 "on" run.
"""

import argparse
import csv
import json
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
URL = "http://127.0.0.1:8000"

# Explicit, so a result never depends on the defaults of the day or on a local .env.
DEFAULT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
BASE_ENV = {
    "MODEL_V1_ID": os.environ.get("MODEL_V1_ID") or DEFAULT_MODEL,
    "PRELOAD_VERSIONS": "v1",
    "DEFAULT_LATEST": "v1",
    "DEVICE": "cuda",
    "DTYPE": "fp32",
    "MAX_BATCH_SIZE": "32",
    "BATCH_WINDOW_MS": "5",
    "MAX_QUEUE_SIZE": "512",
    "REQUEST_TIMEOUT_MS": "2000",
    "MAX_SEQ_LEN": "512",
    # One log line per request would put JSON logging in every measurement.
    "LOG_LEVEL": "WARNING",
}
# For comparisons that must not be truncated by overload protection.
UNLIMITED = {"MAX_QUEUE_SIZE": "1000000", "REQUEST_TIMEOUT_MS": "600000"}


@dataclass
class Run:
    exp: str
    name: str
    env: dict[str, str] = field(default_factory=dict)
    users: int = 128
    load: dict[str, str] = field(default_factory=dict)
    seconds: int = 120
    warmup_s: int = 30
    reset_stats: bool = True


def experiments() -> dict[str, list[Run]]:
    return {
        "smoke": [Run("smoke", "run", users=16, seconds=8, warmup_s=2)],
        "E1": [
            Run("E1", "off", UNLIMITED | {"MAX_BATCH_SIZE": "1"}),
            Run("E1", "on", UNLIMITED),
        ],
        "E2": [
            # Open loop: in a closed loop the window also changes the offered load.
            Run(
                "E2",
                f"window{ms}",
                UNLIMITED | {"BATCH_WINDOW_MS": str(ms)},
                users=300,
                load={"LOAD_MODE": "open", "BENCH_RPS_PER_USER": "1"},
            )
            for ms in (0, 2, 5, 10, 25, 50)
        ],
        "E3": [
            Run("E3", "cpu-fp32", UNLIMITED | {"DEVICE": "cpu"}),
            Run("E3", "gpu-fp32", UNLIMITED),
            Run("E3", "gpu-fp16", UNLIMITED | {"DTYPE": "fp16"}),
        ],
        "E4": overload_runs(),
    }


def overload_runs() -> list[Run]:
    saturation = latest_rps("E1-on")
    if saturation is None:
        return []
    # One request per user per 5 s: a user skips its slot only once a response takes longer than that.
    rps_per_user = 0.2
    users = round(2 * saturation / rps_per_user)
    load = {"LOAD_MODE": "open", "BENCH_RPS_PER_USER": str(rps_per_user)}
    return [
        Run("E4", name, env, users=users, load=load, seconds=120, warmup_s=15, reset_stats=False)
        for name, env in (("shed", {}), ("no-shed", UNLIMITED))
    ]


def latest_rps(suffix: str) -> float | None:
    dirs = sorted(RESULTS.glob(f"*-{suffix}"))
    if not dirs:
        return None
    with (dirs[-1] / "locust_stats.csv").open() as f:
        for row in csv.DictReader(f):
            if row["Name"] == "/predict":
                return float(row["Requests/s"])
    return None


def get(path: str) -> bytes:
    with urllib.request.urlopen(URL + path, timeout=5) as response:
        return bytes(response.read())


def wait_ready(server: subprocess.Popen[bytes], timeout_s: float = 180) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"server exited with {server.returncode}; see server.log")
        try:
            get("/ready")
            return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("server did not become ready")


def locust(run: Run, seconds: int, csv_prefix: Path | None, log: Path) -> None:
    command = [
        "locust", "-f", str(ROOT / "load_tests/locustfile.py"), "--headless", "--host", URL,
        "-u", str(run.users), "-r", str(max(50, run.users // 10)), "-t", f"{seconds}s",
        "--processes", "-1", "--exit-code-on-error", "0", "--stop-timeout", "5", "--only-summary",
    ]  # fmt: skip
    if csv_prefix:
        command += ["--csv", str(csv_prefix), "--csv-full-history"]
        if run.reset_stats:
            command.append("--reset-stats")
    with log.open("ab") as out:
        subprocess.run(
            [sys.executable, "-m", *command], check=True, stdout=out, stderr=out, env=os.environ | run.load
        )


def on_battery() -> bool:
    """A laptop on battery caps GPU and CPU power, and the cap moves with the charge."""
    supplies = Path("/sys/class/power_supply")
    return any(p.read_text().strip() == "Discharging" for p in supplies.glob("*/status"))


def longest_pause_s(history: Path) -> int:
    """Locust writes a history row every second, so a gap means the machine slept or the client stalled."""
    with history.open() as f:
        times = sorted({int(row["Timestamp"]) for row in csv.DictReader(f)})
    return max((b - a for a, b in pairwise(times)), default=0)


def server_cpu_s(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


@contextmanager
def gpu_samples(path: Path) -> Iterator[None]:
    """Clocks and throttle reasons during the run, so a capped run can be recognized afterwards."""
    fields = "timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active"
    with path.open("wb") as f:
        sampler = subprocess.Popen(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv", "-l", "5"], stdout=f
        )
        try:
            yield
        finally:
            sampler.terminate()
            sampler.wait()


def execute(run: Run) -> Path:
    out = RESULTS / f"{date.today().isoformat()}-{run.exp}-{run.name}"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    out.mkdir(parents=True)
    env = BASE_ENV | run.env
    with (out / "server.log").open("wb") as log:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000", "--backlog", "4096"],
            cwd=ROOT, env=os.environ | env, stdout=log, stderr=log,
        )  # fmt: skip
    try:
        wait_ready(server)
        locust_log = out / "locust.log"
        locust(run, run.warmup_s, None, locust_log)
        before = get("/metrics")
        cpu, started = server_cpu_s(server.pid), time.monotonic()
        with gpu_samples(out / "gpu.csv"):
            locust(run, run.seconds, out / "locust", locust_log)
        cpu_cores = (server_cpu_s(server.pid) - cpu) / (time.monotonic() - started)
        (out / "metrics_before.prom").write_bytes(before)
        (out / "metrics_after.prom").write_bytes(get("/metrics"))
        (out / "system.json").write_text(json.dumps(json.loads(get("/system")), indent=2))
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    config: dict[str, Any] = {
        "experiment": run.exp,
        "config": run.name,
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", ".", ":!results")),
        "server_env": env,
        "users": run.users,
        "load_env": run.load,
        "steady_seconds": run.seconds,
        "stats_include_ramp_up": not run.reset_stats,
        "warmup_seconds_unrecorded": run.warmup_s,
        "server_process_cpu_cores": round(cpu_cores, 2),
        "client": {
            "shares_machine_with_server": True,
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
        },
    }
    # config.json is what marks a directory as a result, so an invalid run never gets one.
    pause = longest_pause_s(out / "locust_stats_history.csv")
    if pause > 5:
        raise SystemExit(f"{out}: invalid, the machine or client paused for {pause} s; delete it and rerun")
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def cpu_model() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiments", nargs="+", choices=["smoke", "E1", "E2", "E3", "E4"])
    selected = parser.parse_args().experiments
    if selected != ["smoke"] and git("status", "--porcelain", "--", ".", ":!results"):
        raise SystemExit("commit first: results must map to a commit")
    if selected != ["smoke"] and on_battery():
        raise SystemExit("on battery power: plug in first, or the runs measure the power cap")
    try:
        get("/health")
    except OSError:
        pass
    else:
        raise SystemExit(f"something is already serving {URL}")
    for name in selected:
        runs = experiments()[name]  # rebuilt each time: E4 reads E1's results
        if not runs:
            raise SystemExit("E4 needs an E1-on result first")
        for run in runs:
            print(f"{run.exp} {run.name}: {run.users} users, {run.seconds} s", flush=True)
            print(f"  -> {execute(run).relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
