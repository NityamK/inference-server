# Design log

## Phase 1: serving skeleton

| Decision | Rejected | Why |
|---|---|---|
| All model work on a one-thread executor from day one | Inline calls until Phase 2 | One blocking forward pass freezes every connection, including `/health` |
| `max_workers=1` | More threads | Work on one GPU serializes anyway; also keeps the tokenizer single-threaded |
| Lifespan blocks until load + warmup succeed; failure exits | Background load with `/ready`=503 | No half-loaded state. Cost: probes get connection refused during load, which `startupProbe` covers in Phase 7 |
| Read-only version dict, `latest` from config | Early registry | Swap and unload semantics belong to Phase 4 |
| Loader and GPU probe injected into `create_app` | Patching `from_pretrained` | Fast tests run the real app without importing torch |
| Explicit `dtype` in `from_pretrained` | Default | transformers v5 defaults to `"auto"`, which would corrupt the fp32/fp16 comparison (E3) |
| Warmup runs three batches: longest full, single short, mixed-length full | Longest full batch only | The longest batch surfaces OOM, but unpadded and mixed-length inputs still had slow first calls |
| One GPU→CPU copy per batch (`stack(...).tolist()`) | `.item()` per row | Each `.item()` waits for the GPU |
| Pure ASGI middleware | `BaseHTTPMiddleware` | It runs the app in a separate task, complicating contextvars and cancellation |
| Request ID in a contextvar and in `scope["state"]` | Contextvar only | The catch-all 500 handler runs after the contextvar is reset |
| `format_exc_info` for tracebacks | `dict_tracebacks` | It records local variables, which include user text |
| GPU probe on its own thread with a timeout; any failure gives nulls | `asyncio.to_thread` | Review found hung probes filled the shared pool and delayed shutdown |
| `/system` skips torch when CUDA is not initialized | `torch.cuda.is_available()` check | A CPU-mode server must not create a CUDA context to report on it |

### Known limitations
- Client disconnects do not cancel inference: uvicorn does not cancel handlers. A disconnected client's Future
  will not be `done()` either, so Phase 2/3 must rely on deadlines or add a disconnect watcher.
- `ready` flips only in lifespan shutdown, after uvicorn has closed its listeners, so `/ready` never shows
  draining; executor shutdown has no timeout (both Phase 3).
- SIGTERM during model load waits for the load to finish.
- The executor queue is unbounded and has no deadlines (Phase 3).
- Request bodies are buffered and parsed before the length check; enforce a body limit at the proxy.
- A thread stuck in NVML still delays interpreter exit. Logs are written synchronously on the event loop.

## Phase 2: dynamic batching

| Decision | Rejected | Why |
|---|---|---|
| Window measured from the oldest item's enqueue | From dequeue | Work that already waited behind a running batch should not wait again beside an idle GPU. Cost: some batches are smaller under moderate load; E2 should compare |
| Collector awaits each batch before gathering the next | Pipelined dispatch | One worker runs one batch at a time, so the queue fills during compute anyway; an early batch could not accept late arrivals |
| One processor and queue per version, executor shared | Queue shared across versions | A batch runs on one model, and Phase 4 must drain versions separately |
| `submit` is `submit_many` of one | Separate paths | One code path; all items of a request enqueue together, so Phase 3 can admit or reject it whole |
| A failed explicit batch fails as a whole and withdraws unstarted items | Partial results | The response has no per-item error, and nobody is waiting for the rest |
| Stop marker in the FIFO queue | Cancelling the collector | Everything accepted is ahead of the marker, so draining needs no extra state |
| Batch list filled in place | Returning a list | If the collector is cancelled mid-gather, its `finally` can still fail those Futures |
| Result count checked before any Future resolves | `zip(strict=True)` alone | It would resolve a prefix before raising |
| New `InferenceError` per Future, cause logged once | Sharing the exception | A shared instance collects every waiter's traceback, and 32 requests would log it 32 times |
| Traceback frames cleared on the worker | Letting the event loop drop them | Another version's batch can start before the loop handles the failure, while the tensors are still held |
| Queue wait ends when the worker starts | When the batch is dispatched | With several versions on one executor, waiting for it is queueing, not compute |

Fixed from Phase 1: tensors held by tracebacks; request IDs lost across the executor (queue items carry them).

### Known limitations
- The queue is unbounded, items have no deadline and drain has no timeout (all Phase 3). Executor threads cannot
  be interrupted, so a hung forward pass blocks shutdown.
- Disconnected clients still use batch slots: nothing cancels their handler, so their Future is not done.
- A large `/batch-predict` is FIFO with single requests and delays those behind it.
- Batches mix lengths, so one long text pads the rest (length bucketing is a stretch goal).
- If the collector crashes, requests get 503 but `/ready` stays 200.

## Phase 3: backpressure, deadlines, drain

| Decision | Rejected | Why |
|---|---|---|
| Reject at admission with 503 when the queue is full | Let it grow | By Little's law wait = depth / throughput, so an unbounded queue turns overload into unbounded latency |
| 503, not 429 | 429 | The server is out of capacity; no individual client broke a rate limit |
| A request is admitted whole or not at all, with no `await` in between | Enqueue until full | A half-admitted batch would spend GPU time on an answer that can only be an error |
| Queue size N+1, last slot for the stop marker | N | `put_nowait(None)` would raise on a full queue, so shutdown would fail exactly under overload |
| Deadline checked by the waiter's timer and again before dispatch | Timer only | On a busy loop the collector can run before a timer that is already due |
| Deadline counts from enqueue and covers compute | Queue wait only | The client cares about total time, and it bounds how long a request can be in flight |
| Drain timeout cancels the collector, whose `finally` fails what is left | Walk the queue from `stop()` | One owner for the queue and the open batch |
| Chain to uvicorn's SIGTERM handler | Flip readiness in lifespan shutdown | uvicorn closes listeners first, so no probe could see the flip |
| `/ready` fails while draining but `/predict` still works | Reject immediately | Load balancers keep routing until they notice; rejecting then would be dropped requests |
| `executor.shutdown(wait=False)` | `wait=True` in a thread | Idle unless a drain timed out, and then the wait has no bound |
| uvloop + httptools | asyncio + h11 | Event loop CPU is the ceiling once batching makes compute cheap |

Fixed from earlier phases: unbounded queue, no deadlines, unbounded drain, `/ready` never showing draining.

### Known limitations
- Cancelled and expired items hold queue slots until the collector reaches them.
- Deadlines are not rechecked after a batch is handed to the executor. With several versions on one executor, a
  batch can wait there for at most one batch of each other version.
- A running forward pass cannot be interrupted. Its requests fail on time, but the thread keeps the process alive
  until it returns; Kubernetes' SIGKILL is the backstop.
- Disconnected clients still use a batch slot until their deadline.
- SIGTERM during model load still waits for the load.

## Phase 4: versions and hot swap

| Decision | Rejected | Why |
|---|---|---|
| Lookup and in-flight count in one synchronous step | Lock around every request | Single-threaded loop: with no `await` in between, an unload cannot start in the gap |
| Lock only for load/unload; `set_latest`/`rollback` are lock-free | One lock for everything | A rollback must not wait behind a ten-second load |
| Weights load on their own thread; warmup on the inference thread | Both on the inference thread | Loading there stalls every request for its duration. Warmup is a forward pass, so it stays serialized |
| Hot-load warmup is small and split into one executor job per step | One full-size warmup | With real weights, v2's full warmup stalled v1 past its deadline and returned 504s. Fakes cannot show this: their warmup costs nothing |
| Full-size warmup at startup | Small everywhere | No traffic to stall, and it surfaces OOM |
| Warmup stays on the shared CUDA stream | Own thread and stream | Own thread alone does not help (threads share the default stream), and a second stream makes v1's latency depend on GPU scheduling |
| Unload: hide, wait for in-flight, stop processor, free memory on the inference thread | Free once in-flight is 0 | A timed-out request leaves `in_flight` while its batch is still running |
| In-flight wait has no timeout of its own | Separate timeout | Every request already has a deadline |
| `load` does not change `latest` | Load and switch together | Lets an operator check the version directly first |
| Only configured model IDs can be loaded | Any hub ID in the request | Loading an arbitrary checkpoint is close to running arbitrary code |
| No ADMIN_TOKEN means admin is disabled (403) | Open by default | Fails closed |
| `/ready` fails if latest's collector died; `/health` does not | Both | Stops traffic; restarting automatically would hide the bug |

Fixed from Phase 2: `/ready` staying 200 after a collector crash.

### Known limitations
- A hot load does not test the largest batch, so a version that only runs out of memory at full size is found
  by its first full batch.
- Both versions are in memory during a swap. If v2 does not fit, the load fails and v1 is unaffected, but a v1
  batch that needs memory at that moment can also fail.
- Cancelling an admin load does not stop the loading thread; its model is discarded when it finishes.
- History and the latest pointer are per process: after a restart, or on another replica, `DEFAULT_LATEST` applies.

## Phase 5: metrics and dashboard

| Decision | Rejected | Why |
|---|---|---|
| Histograms | Averages, summaries | Buckets can be summed across pods and quantiles taken afterwards; a mean hides the tail, and per-pod quantiles cannot be averaged |
| Buckets dense at 1-100 ms, top at 10 s | Library defaults | A quantile is interpolated inside one bucket, so bucket width is its error; the top must exceed the deadline |
| Queue wait per item, compute per batch | Both per item | An item shares its batch's compute; counting it per item would weight compute by batch size |
| Dashboard stacks means, not p99s | Stacked p99 | Quantiles do not add up |
| Requests measured in the middleware | In the routes | Includes parsing, validation errors and crashes |
| Version label is only ever a loaded version, or `none` | The client's string | Client input as a label creates unbounded time series |
| Queue depth read at scrape time | inc/dec | Cannot drift from the real queue |
| GPU polled in the background; unknown is NaN | Probe on scrape; 0 | A hung driver must not hang `/metrics`, and unknown must not look idle |
| One `CollectorRegistry` per app | Global default | Tests build many apps in one process |
| Own middleware counters | prometheus-fastapi-instrumentator | It would duplicate the HTTP metrics without the version label |
| Dashboard JSON generated by a script; a test checks every metric name exists | Hand-edited JSON | A renamed metric otherwise shows as an empty panel |

### Known limitations
- Compute and batch size are recorded for successful batches only.
- The server keeps one Prometheus target in Compose; the pod-count panel is meaningful on Kubernetes.

## Phase 6: benchmarks

| Decision | Rejected | Why |
|---|---|---|
| One server process per configuration, settings passed explicitly | Reuse one server, rely on defaults | A result must not depend on a local `.env` or on the previous run |
| E1 and E3 closed loop; E2 and E4 open loop | One style | Closed loop measures capacity. In it the window also changes the load (E2), and overload cannot happen (E4) |
| Failures get their own stats row | One row | A 503 takes milliseconds, so mixing it in would make an overloaded server look fast |
| E1-E3 lift the queue bound and deadline | Production limits | Overload protection would truncate the tail being compared |
| Log level WARNING | INFO | Per-request JSON logging would be part of every measurement |
| Refuse to run on battery, sample GPU clocks and throttle reasons, reject runs with a pause | Trust the run | The first attempt ran on battery: the GPU was power capped and the VM slept mid-run. Nothing in the CSV summary said so |
| `config.json` is written last and marks a valid result | Validate later | An aborted run cannot reach the README |
| README tables generated | Copied by hand | No number without a CSV |

### Known limitations
- The load generator shares the machine, and each configuration runs once.
- E4 includes the ramp-up.

## Phase 7: container and Kubernetes

| Decision | Rejected | Why |
|---|---|---|
| Two image targets; CPU torch from its own index | One image | The CUDA build adds gigabytes a CPU pod never uses |
| Weights baked into the image, offline at runtime | Download at start | A new pod must not depend on the hub, and scale-out is already slow. Cost: image size, a rebuild per model |
| Weights fetched by calling `from_pretrained` | `hf download` patterns | Patterns missed files, which only showed up when starting offline |
| `startupProbe` on `/ready` | Long `initialDelaySeconds` | Liveness stays off exactly as long as loading takes |
| Liveness on `/health` only | `/ready` | Overload or a drain must not restart the pod and make the overload worse |
| `preStop` sleep before SIGTERM | SIGTERM at once | Endpoint removal is asynchronous; without it new connections reach a closed listener |
| Grace period > preStop + uvicorn timeout + drain timeout, checked by a test | By hand | Changing one of them silently breaks draining |
| `maxUnavailable: 0` | Default 25% | Pods are slow to start, so capacity must not dip during a rollout |
| Fast scale-up, slow scale-down | Symmetric | Scaling down too early costs a model load |
| `OMP_NUM_THREADS` = CPU limit | Default | torch counts the node's CPUs and then gets throttled |

### Known limitations
- Not run yet: the images, Compose and the cluster. Manifests were checked against the Kubernetes schemas, and the
  CPU dependency set and offline start were checked outside Docker.
- CPU is a poor scaling signal here (see `k8s/hpa.yaml`); queue depth is the right one.
- Admin actions reach one pod behind the Service, so a hot swap across replicas needs a rollout instead.

## Phase 8: CI

| Decision | Rejected | Why |
|---|---|---|
| CI starts the image offline and sends a prediction | Build only | A missing weight file builds fine and fails at start |
| No GPU job | Self-hosted runner | Cost; `make gpu-test` covers it locally |
