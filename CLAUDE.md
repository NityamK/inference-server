# ML Inference Server

From-scratch model server: FastAPI + asyncio dynamic batching + versioned hot-swap + Prometheus/Grafana + K8s HPA.
Full spec: @docs/SPEC.md · Design decisions log: @docs/DESIGN.md

## Commands
- Install: `uv sync`
- Run dev server: `uv run uvicorn app.main:app --port 8000` (always 1 worker)
- Fast tests (fake model, no GPU/network): `uv run pytest -m "not gpu" -q`
- GPU smoke tests: `uv run pytest -m gpu -q`
- Lint/format/types: `uv run ruff check --fix . && uv run ruff format . && uv run mypy app`
- Full stack: `docker compose up --build` → API :8000, Prometheus :9090, Grafana :3000
- Benchmarks: `/bench <experiment>` (skill) — never invent numbers
- K8s: `/k8s-up` (skill)

## Layout
- `app/batching/processor.py` — BatchProcessor (core; Queue + Future + collector task)
- `app/models/registry.py` — ModelRegistry, ModelHandle (versions, latest pointer, drain-safe unload)
- `app/models/loader.py` — tokenizer+model load, device/dtype selection, warmup, `predict_batch`
- `app/api/` — predict, admin, health/system routers · `app/metrics/` · `app/middleware/logging.py`
- `tests/fakes.py` — FakePredictor (echo, configurable delay/failure) used by all unit tests

## Hard rules
- Every endpoint is `async def`. No blocking work on the event loop: tokenization + forward pass go through
  `asyncio.get_running_loop().run_in_executor(...)`. Never `asyncio.get_event_loop()`, never `time.sleep`.
- One inference executor per device with `max_workers=1`; parallelism comes from batching, not threads.
- All config via `app/config.py` (pydantic-settings, env vars). No hardcoded model IDs, sizes, timeouts.
- Every Future put in a queue must be resolved exactly once (result / exception / timeout), including on shutdown.
- Unit tests must not download models or touch the GPU — use `FakePredictor`. Real models only under `@pytest.mark.gpu`.
- Benchmark numbers in README/docs must come from CSVs under `results/`. If a number isn't measured, write `TBD`.
- Prometheus metric names use base units and suffixes (`_seconds`, `_bytes`, `_total`).
- Status codes: 404 unknown version, 422 validation, 500 model error, 503 overloaded/draining/not-ready (+Retry-After), 504 deadline.

## Learning mode (the owner is learning — respect this)
- For `app/batching/processor.py` (collector loop), `registry.py` swap/unload, and shutdown drain:
  explain the design and the failure modes FIRST, write the tests, and leave the core logic as a clearly
  marked `TODO(human)` for the owner to implement unless they explicitly say "write it".
- After finishing a phase, append a short entry to `docs/DESIGN.md`: decision, alternatives rejected, why.
- Prefer explaining *why* over long code dumps. Point out concurrency hazards explicitly.

## Workflow
- One phase at a time (see SPEC §5). Plan first, then implement, then run fast tests + ruff + mypy before saying done.
- Commit at the end of each phase with a conventional commit message.
- Use the context7 tools for current FastAPI / transformers / prometheus-client / Kubernetes API docs instead of guessing.
