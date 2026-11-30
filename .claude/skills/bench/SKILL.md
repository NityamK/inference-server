---
name: bench
description: Run a reproducible load-test experiment (E1–E5 from docs/SPEC.md) against the inference server with Locust headless, saving CSVs plus config/system snapshots under results/.
disable-model-invocation: true
argument-hint: "<E1|E2|E3|E4|E5|smoke> [extra notes]"
---

Run benchmark experiment **$ARGUMENTS** for this repo. Follow exactly:

1. Preconditions — stop and tell me if any fails:
   - `git status` is clean (results must map to a commit). Record `git rev-parse --short HEAD`.
   - Server is up and warmed: `curl -s http://localhost:8000/ready` returns ready.
   - Capture `curl -s http://localhost:8000/system` and `nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv`.
2. Look up the experiment definition in docs/SPEC.md §3.6. For each configuration in the experiment,
   restart the server with the env overrides for that config (tell me the exact command if the server is
   not managed by docker compose), wait for /ready, and run a 30 s warmup that is NOT recorded.
3. Run Locust headless with `--processes -1`, `--csv results/<YYYY-MM-DD>-<exp>-<config>/locust`,
   `--csv-full-history`, steady-state duration ≥ 120 s. Use the LoadTestShape in load_tests/locustfile.py
   for ramp experiments.
4. In each run dir write `config.json` (all server env settings, users, duration, git SHA, client host
   info incl. whether Locust shares the machine) and `system.json`.
5. Watch for client saturation: if Locust's CPU warning appears or RPS plateaus while latency stays flat,
   say so — that run measures the load generator, not the server.
6. When done, hand off to the `bench-analyst` subagent to validate and summarize. Report the table to me.
   Never write any number into README or docs that is not in these CSVs.
