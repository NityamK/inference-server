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
- A failed batch's tensors stay referenced by the traceback until the event loop handles it, so the next
  batch can briefly overlap them. Clear frames on the worker in Phase 2.
- Request bodies are buffered and parsed before the length check; enforce a body limit at the proxy.
- A thread stuck in NVML still delays interpreter exit. Logs are written synchronously on the event loop.
- `run_in_executor` does not copy contextvars, so Phase 2 must carry request IDs in queue items.
