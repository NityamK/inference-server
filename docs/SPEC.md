# ML Inference Server — Spec v2 (resume + learning edition)

A from-scratch model server for transformer text classification, with dynamic batching, safe hot-swap model versioning, backpressure, full observability, and Kubernetes autoscaling. Comparable in spirit to Triton / TF Serving, but small enough to explain end to end in an interview.

**What this project must prove to a reviewer:** you understand *why* batching helps on a GPU, *where* latency comes from (queue wait vs compute), *what happens under overload*, and *how a stateful, slow-to-start service behaves in Kubernetes*. Every feature below exists to produce a measurable result or an interview story. Anything that doesn't is cut or marked stretch.

---

## 0. What changed from v1 (and why)

| Change | Why it matters |
|---|---|
| **Benchmarks are an ablation study, not one number.** Batching on/off, batch-window sweep, CPU vs GPU, fp32 vs fp16, overload with/without load shedding. | "Batching improved throughput 6.2× at equal p99" beats "handles 500 rps". Reviewers trust controlled comparisons. |
| **Latency split into `queue_wait` + `compute`** metrics. | This is the core batching tradeoff. You can point at a Grafana panel and explain it. |
| **Backpressure / load shedding**: bounded queue → `503 + Retry-After`. Per-request deadlines; expired/cancelled requests are dropped *before* they reach the GPU. | Separates a toy from a production system. Classic distributed-systems interview topic. |
| **Hot swap is drain-safe**: each version owns its own `BatchProcessor`; `latest` is an atomic pointer flip; old versions unload only after in-flight requests finish. | v1 said "hot swap" but didn't define correctness. Now it has a testable invariant. |
| **Raw `AutoModel` + tokenizer instead of `pipeline()`**, run under `torch.inference_mode()`, optional fp16. | You control padding, batching, dtype, device. `pipeline()` hides the parts you're supposed to be demonstrating. |
| **One GPU worker thread per process** (`ThreadPoolExecutor(max_workers=1)`), one uvicorn worker per container, and scale-out via replicas. | Multiple threads on one GPU don't add throughput. Batching does. Being able to explain this choice is a strong signal. |
| **Default batch window 5 ms, not 50 ms**, chosen by a sweep. Dispatch when the batch is full *or* the window expires. | On a GPU, DistilBERT runs a batch in a few ms. A 50 ms wait would dominate p99. The sweep shows that you measured it. |
| **K8s autoscaling runs CPU-mode pods**; GPU numbers come from single-node benchmarks. | One consumer GPU can't be split across 2–8 pods without time-slicing. Being honest about this beats a broken demo. GPU time-slicing is a stretch goal. |
| **Graceful shutdown is K8s-aware**: on SIGTERM, flip `/ready` to 503 → preStop sleep → drain queue → exit. `startupProbe` covers slow model load. | Zero-downtime rollouts actually work, and you can explain why. |
| **Grafana is auto-provisioned** (datasource + dashboard), and `docker compose up` gives a working dashboard. | A reviewer can run it in one command. |
| **CI (GitHub Actions)**: ruff, mypy, pytest with a fake model, docker build. | Cheap, expected at FAANG level, and makes the repo look maintained. |
| **`docs/DESIGN.md`** design doc with tradeoffs, failure modes, and rejected alternatives. | This is the file you walk interviewers through. |
| **Modern torch install**: `cu121` is obsolete. On Linux, `pip install torch` from PyPI ships a CUDA build. Use the `cu128`/`cu130` index only if your driver needs it (`nvidia-smi`). | The v1 command installs a years-old wheel. |
| **Use `asyncio.get_running_loop()`**, not `get_event_loop()`. | `get_event_loop()` is deprecated inside coroutines. |
| **v2 model is a different architecture** (RoBERTa-large sentiment) | Per-version latency panels in Grafana show a real difference, which makes versioning and canary demos meaningful. |

---

## 1. Tech stack

- Python 3.11+, **uv** for env/deps (`pyproject.toml`), ruff, mypy, pytest + pytest-asyncio
- FastAPI (all `async def`), uvicorn (1 worker per container), pydantic v2 + pydantic-settings
- PyTorch + HF Transformers (`AutoTokenizer`, `AutoModelForSequenceClassification`)
- prometheus-client (+ prometheus-fastapi-instrumentator for HTTP metrics), nvidia-ml-py (NVML) for GPU gauges
- structlog (or python-json-logger) + `contextvars` for request-ID propagation
- Locust (`FastHttpUser`, `LoadTestShape`) for load, pandas + matplotlib for result plots
- Docker (multi-stage, `cpu` and `gpu` targets), Docker Compose, minikube, kubectl, metrics-server

**Models**
- `v1`: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
- `v2`: `siebert/sentiment-roberta-large-english` (bigger, slower, more accurate, and it uses the same POSITIVE/NEGATIVE labels)

All model IDs, versions, and tunables come from env vars. None are hardcoded.

---

## 2. Architecture

```
client ──HTTP──▶ FastAPI (event loop, async only)
                   │  validate (pydantic) → assign request_id → resolve version ("latest" → v1)
                   ▼
           ModelRegistry ──▶ ModelHandle[v1] ──▶ BatchProcessor[v1]
                                                   │ asyncio.Queue (bounded) of (input, Future, deadline, request_id)
                                                   │ collector task: wait for 1st item → gather until
                                                   │   max_batch_size OR batch_window_ms elapsed
                                                   │ drop expired/cancelled → run_in_executor(gpu_executor, model.predict_batch)
                                                   ▼
                                           ThreadPoolExecutor(max_workers=1) → GPU/CPU
                                                   │ results → future.set_result() per request (index-aligned)
                   ◀───────────────────────────────┘
```

**Key invariants (put these in DESIGN.md and test them):**
1. The event loop never runs tokenization or model forward passes.
2. Every enqueued Future is resolved exactly once: result, exception, or timeout. No leaks, including on shutdown.
3. Result `i` of a batch goes to the requester of input `i`.
4. A version is never unloaded while it has in-flight requests.
5. Flipping `latest` is atomic, so a single request never sees a half-loaded model.
6. Under overload, the server rejects fast (503) instead of letting latency grow without bound.

---

## 3. Modules and requirements

### 3.1 Serving basics
- Lifespan context manager loads configured versions on startup, **warms up** each one (dummy batch at max size), then marks ready.
- `POST /predict` `{"text": str, "version": "latest"}` → `{"label","score","version","latency_ms","request_id"}`
- `POST /batch-predict` `{"texts": [str], "version"}` → `{"results":[{"label","score"}], "batch_size", "latency_ms", "version", "request_id"}`. Items go through the same `BatchProcessor`, so explicit batches and dynamic batching share one code path.
- `GET /health` (liveness: process is alive), `GET /ready` (readiness: ≥1 model loaded, warmed, not draining) → `{"status","models_loaded"}`
- `GET /system`: device, GPU name, VRAM used/total (torch.cuda + NVML), torch/CUDA versions, executor and queue config
- Validation: `text` non-empty and at most `MAX_TEXT_CHARS`; `texts` length at most `MAX_EXPLICIT_BATCH`; unknown version → 404
- Status codes: 200 OK · 404 unknown version · 422 validation · 500 model error · 503 queue full / draining / not ready (with `Retry-After`) · 504 deadline exceeded
- Errors return a consistent JSON envelope: `{"error": {"code","message","request_id"}}`

### 3.2 Concurrency
- `loop = asyncio.get_running_loop(); await loop.run_in_executor(executor, fn, batch)` for all inference.
- One executor per device with `max_workers=1`. Document the reasoning.
- Handle 500+ concurrent connections without blocking (verified by test and Locust).

### 3.3 Dynamic batching (the centerpiece)
`BatchProcessor(predict_fn, max_batch_size, batch_window_ms, max_queue_size, request_timeout_ms, executor)`
- `async submit(item, request_id) -> result`: creates a Future, `put_nowait` into a bounded `asyncio.Queue`, and raises `QueueFullError` (→ 503) when full. Awaits with `asyncio.wait_for(…, timeout)`.
- Collector loop: `await queue.get()` for the first item (no busy-polling), then gathers more until `max_batch_size` or the window expires (`asyncio.wait_for(queue.get(), remaining)`).
- Before dispatch, drop items whose Future is `done()` (client timed out or disconnected) or whose deadline has passed.
- A single-item batch is just a batch of 1. There's no special path to drift.
- If the model raises, every Future in that batch gets the exception. The collector loop must survive and keep serving.
- `async stop(drain=True)`: stop accepting new items, finish queued work up to `drain_timeout`, and fail the rest with 503.
- Metrics: batch size histogram, queue depth gauge, queue-wait histogram, compute-time histogram, rejected counter by reason.
- **Learning goal: write the collector loop yourself.** See section 7.

### 3.4 Model versioning
- `ModelRegistry`: `dict[str, ModelHandle]` plus `latest` pointer and `history` stack, guarded by an `asyncio.Lock` for mutations. Reads are lock-free (pointer read).
- `ModelHandle`: version, model id, device, dtype, loaded_at, load_time_s, request_count, error_count, in_flight, and its `BatchProcessor`.
- `GET /models`; `POST /admin/models/load` (loads in the executor, warms up, then registers; failure leaves the registry unchanged → 500 with reason); `POST /admin/models/set-latest`; `POST /admin/models/rollback`; `DELETE /admin/models/{version}` (refuses `latest`; waits for `in_flight == 0`, stops its processor, frees VRAM).
- Admin routes require an `X-Admin-Token` header (env var).
- Test: hammer `/predict` with `version=latest` while loading v2, setting latest, and rolling back. Expect zero non-2xx responses.

### 3.5 Observability
Prometheus (base units, `_total`, `_seconds`):
- `inference_requests_total{version,status}` · `inference_request_duration_seconds{version}` (end to end)
- `inference_queue_wait_seconds{version}` · `inference_compute_seconds{version}` · `inference_batch_size{version}`
- `inference_queue_depth{version}` · `inference_active_requests` · `inference_rejected_total{version,reason}`
- `model_load_time_seconds{version}` · `model_info{version,model_id,device,dtype}` (gauge = 1)
- `gpu_memory_used_bytes`, `gpu_utilization_ratio` (NVML, refreshed by a background task)

Logging: JSON lines with `ts, level, event, request_id, version, latency_ms`. Request ID comes from the `X-Request-ID` header or a new UUID, is stored in a contextvar, and is echoed in the response header. Each batch log line lists its member `request_id`s, so you can trace one request into its batch.

Grafana: provisioned datasource + dashboard JSON. Panels: RPS by version/status, p50/p95/p99 end-to-end, **queue-wait vs compute stacked**, batch-size heatmap, queue depth, rejections, GPU memory/util, pod count (K8s).

### 3.6 Load testing and benchmarks
- `locustfile.py`: `FastHttpUser`; tasks for single predict and small explicit batches; a `LoadTestShape` ramp 10 → 100 → 500 users; `--csv` output.
- Run Locust headless and with `--processes -1` so the load generator isn't the bottleneck. Record the client machine and note whether it shares the host with the server.
- `bench/run_matrix.py` runs the experiments below. Each run gets its own `results/<date>-<exp>/` with Locust CSVs, a server config snapshot, `/system` output, and git SHA. `bench/plot.py` produces the PNGs used in the README.

| Exp | Variable | Hold constant | Output |
|---|---|---|---|
| E1 | batching off (`max_batch_size=1`) vs on | GPU, fp32, fixed users | throughput and p99 bar chart |
| E2 | `batch_window_ms` ∈ {0,2,5,10,25,50} | GPU, load | latency–throughput tradeoff curve |
| E3 | CPU vs GPU × fp32 vs fp16 | batching on | throughput table |
| E4 | 2× saturation load, shedding on vs off | GPU | p99 and error-rate over time |
| E5 | K8s HPA under ramp | CPU pods | replicas-over-time and p99 chart |

**Rule: no number goes in the README unless it comes from a CSV in `results/`.**

### 3.7 Containers and Kubernetes
- Dockerfile: multi-stage (`builder` → `runtime-cpu` / `runtime-gpu`), non-root UID, model weights downloaded at build time into the image (no cold-start download; document the size tradeoff), `HEALTHCHECK` using Python urllib (slim images have no curl).
- Compose: server (GPU via `deploy.resources.reservations.devices`), Prometheus, Grafana (provisioned).
- K8s (`k8s/`): `configmap.yaml`, `deployment.yaml` (2 replicas, requests/limits, `startupProbe` → `/ready`, `readinessProbe` → `/ready`, `livenessProbe` → `/health`, `preStop` sleep, `terminationGracePeriodSeconds` > drain timeout, `RollingUpdate maxUnavailable: 0`), `service.yaml` (ClusterIP), `hpa.yaml` (autoscaling/v2, CPU 70%, 2–8, with `behavior` scale-down stabilization).
- `make k8s-up`: minikube start, enable metrics-server, build the image into minikube, apply, and wait for rollout.

### 3.8 Quality
- Unit tests use a **fake predictor** (deterministic, configurable delay and failure). No network or model download, so they run in under 10 s.
- `tests/test_batching.py`: batch formation by size and by window; ordering/index alignment; 1-item batch; model exception fans out and the loop survives; queue full → rejection; deadline expiry drops before dispatch; cancelled futures skipped; drain on stop resolves everything.
- `tests/test_concurrency.py`: 50 and 500 concurrent submits. Each gets *its own* answer (fake model echoes input), and the max batch size is never exceeded.
- `tests/test_registry.py`: load/set-latest/rollback/unload semantics, load failure leaves state unchanged, no unload while in-flight.
- `tests/test_api.py`: httpx `AsyncClient` with the app wired to the fake model; all status codes.
- Marker `@pytest.mark.gpu` for real-model smoke tests (skipped in CI).
- CI: GitHub Actions → `ruff check`, `ruff format --check`, `mypy app`, `pytest -m "not gpu"`, `docker build --target runtime-cpu`.

---

## 4. Config (env vars, `.env.example`)
`MODEL_V1_ID, MODEL_V2_ID, PRELOAD_VERSIONS, DEFAULT_LATEST, DEVICE (auto|cuda|cpu), DTYPE (fp32|fp16), MAX_BATCH_SIZE, BATCH_WINDOW_MS, MAX_QUEUE_SIZE, REQUEST_TIMEOUT_MS, DRAIN_TIMEOUT_S, MAX_TEXT_CHARS, MAX_EXPLICIT_BATCH, MAX_SEQ_LEN, ADMIN_TOKEN, LOG_LEVEL, HF_HOME`

---

## 5. Build order with definition of done

Commit at the end of each phase. Tests are written in the phase that adds the code, not at the end.

| # | Phase | Done when |
|---|---|---|
| 1 | Skeleton: uv project, config, lifespan load + warmup, `/predict`, `/health`, `/ready`, `/system`, error envelope, JSON logs + request ID | `curl /predict` works on GPU; `/system` shows the GPU; device is logged at startup |
| 2 | Executor offload + `BatchProcessor` + fake predictor + full batching tests | all batching tests green; 500-concurrent test passes; `/batch-predict` uses the processor |
| 3 | Backpressure + deadlines + drain-on-shutdown | queue-full returns 503; timeout returns 504; SIGTERM test shows no lost futures |
| 4 | `ModelRegistry` + admin API + hot-swap test | swap-under-load test shows 0 errors |
| 5 | Metrics + Grafana provisioning + Compose | `docker compose up` gives a live dashboard with queue-wait vs compute visible |
| 6 | Locust + bench matrix E1–E4 + plots | `results/` has CSVs; README table is generated from them |
| 7 | Dockerfile targets + K8s manifests + E5 | HPA scales 2 → 4+ under load; screenshot and CSV captured |
| 8 | CI + DESIGN.md + README polish | green badge; README has architecture, how batching works, results, and how to run it |

Rough pace: phases 1–3 are the core and take the most thought. Phases 5–8 are mostly configuration.

---

## 6. Stretch goals (ranked by resume value per hour)
1. **Autoscale on queue depth** instead of CPU (Prometheus Adapter or KEDA). This is the right signal for a batching server, and a great "why CPU HPA is wrong here" story.
2. **Canary routing**: `latest` splits traffic between two versions by weight, with automatic rollback when the canary's error rate passes a threshold.
3. **Length-bucketed batching**: group by token length to cut padding waste; add a `padding_ratio` metric; measure the gain.
4. **Alternate backend**: ONNX Runtime or `torch.compile`; add it to E3.
5. **OpenTelemetry tracing** (Jaeger in Compose) with spans for queue wait, batch, and forward.
6. **GPU time-slicing in minikube** so GPU pods can scale too.

---

## 7. Learning plan (do this, or the project won't hold up in interviews)
- **Write these yourself, with Claude as reviewer:** the `BatchProcessor` collector loop, the registry swap/unload logic, and the shutdown drain. Let Claude scaffold everything else.
- After each phase, run `/quiz-me` (included in the starter kit) and be able to answer:
  - P2: Why does batching help on GPU but much less on CPU? What happens to p99 if the window is too long? Too short?
  - P3: Why bound the queue? What's Little's Law telling you about queue depth vs latency? Why 503 and not 429?
  - P4: How do you guarantee no request hits a model being unloaded? What if load fails halfway?
  - P5: Why are histograms better than averages here? How does Prometheus compute p99 from buckets, and what's the error?
  - P7: Why is CPU a poor HPA signal for this service? What do readiness, liveness, and startup probes each protect against? Walk through a rolling update with zero dropped requests.
- Keep `docs/DESIGN.md` as a running log of decisions and rejected alternatives.

---

## 8. Resume bullet templates (fill only from `results/`)
- Built a from-scratch ML inference server (FastAPI, asyncio, PyTorch/CUDA) with a dynamic batching scheduler that raised GPU throughput **[X]×** (from **[A]** to **[B]** req/s) at a p99 of **[Y] ms**, verified by a controlled Locust ablation study.
- Designed a backpressure and deadline-aware queue that held p99 under **[Y] ms** at 2× saturation load by shedding **[Z]%** of excess traffic with 503s, compared with unbounded latency growth without shedding.
- Implemented zero-downtime model hot-swap and rollback across model versions with reference-counted draining, validated by **[N]** concurrent requests during swaps with **0** failures.
- Deployed on Kubernetes with HPA (2 → **[K]** pods), startup/readiness probes, and graceful SIGTERM draining; instrumented with Prometheus and Grafana, splitting latency into queue-wait and compute.
