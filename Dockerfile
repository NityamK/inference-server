# Targets: runtime-gpu (CUDA torch from PyPI) and runtime-cpu (much smaller, for Kubernetes).
FROM python:3.12-slim-bookworm AS base
WORKDIR /srv

FROM base AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./

FROM builder AS builder-gpu
RUN uv sync --frozen --no-default-groups

# The lockfile's torch is the CUDA build, so install everything else from the lock, then the same torch
# version from the CPU index. That one wheel is pinned by version, not by hash.
FROM builder AS builder-cpu
RUN uv venv \
 && uv export --frozen --no-default-groups --no-emit-project --prune torch -o requirements.txt \
 && uv pip install --no-deps -r requirements.txt \
 && uv export --frozen --no-default-groups --no-emit-project --no-hashes --no-annotate \
      | sed -n 's/^torch==\([^ ;]*\).*/\1/p' > torch-version \
 && uv pip install "torch==$(cat torch-version)" --default-index https://download.pytorch.org/whl/cpu

# Weights are baked in: pods start without a download and without depending on the hub. The price is a
# larger image and a rebuild per model change. MODEL_V2_ID is optional.
FROM builder-cpu AS weights
ARG MODEL_V1_ID
ARG MODEL_V2_ID=""
ENV HF_HOME=/models
RUN test -n "$MODEL_V1_ID" || { echo "build with --build-arg MODEL_V1_ID=..."; exit 1; }
COPY docker/download_models.py ./
RUN .venv/bin/python download_models.py "$MODEL_V1_ID" "$MODEL_V2_ID"

FROM base AS runtime
ARG MODEL_V1_ID
ARG MODEL_V2_ID=""
ENV PATH=/srv/.venv/bin:$PATH PYTHONUNBUFFERED=1 \
    HF_HOME=/models HF_HUB_OFFLINE=1 \
    MODEL_V1_ID=$MODEL_V1_ID MODEL_V2_ID=$MODEL_V2_ID
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
COPY --from=weights --chown=10001:10001 /models /models
COPY app ./app
USER 10001
EXPOSE 8000
# /health, not /ready: a container that is still loading or is draining must not be marked unhealthy.
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
# Exec form, so SIGTERM reaches Python. One worker: the queue and the model belong to one process.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "15"]

FROM runtime AS runtime-cpu
ENV DEVICE=cpu
COPY --from=builder-cpu /srv/.venv ./.venv

FROM runtime AS runtime-gpu
COPY --from=builder-gpu /srv/.venv ./.venv
