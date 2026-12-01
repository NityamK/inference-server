import re
import time
import uuid

import structlog
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import REQUEST_ID_HEADER
from app.metrics.metrics import NO_VERSION, Metrics

log = structlog.stdlib.get_logger(__name__)

# Client-supplied IDs end up in logs and response headers, so accept only a safe alphabet.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")


# Measured here, not in the routes, so that parsing, validation failures and crashes are included.
_PREDICTION_PATHS = frozenset({"/predict", "/batch-predict"})


def _request_id(scope: Scope) -> str:
    supplied = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
    return supplied if _VALID_REQUEST_ID.fullmatch(supplied) else str(uuid.uuid4())


class RequestContextMiddleware:
    """Assigns the request ID, echoes it, and writes one access-log line per request.

    Pure ASGI rather than BaseHTTPMiddleware, which runs the app in a separate task and complicates
    contextvars and cancellation.
    """

    def __init__(self, app: ASGIApp, metrics: Metrics) -> None:
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        # Also in scope: the catch-all 500 handler runs after the contextvar is reset.
        scope.setdefault("state", {})["request_id"] = request_id
        status: int | None = None
        started = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        measured = scope["path"] in _PREDICTION_PATHS
        if measured:
            self.metrics.active.inc()
        with structlog.contextvars.bound_contextvars(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_id)
            except Exception:
                if status is None:  # nothing sent yet, so the catch-all handler will send a 500
                    status = 500
                log.exception("unhandled_exception")
                raise
            finally:
                # status stays None if the request was cancelled before a response started.
                elapsed_s = time.perf_counter() - started
                if measured:
                    version = scope["state"].get("version", NO_VERSION)
                    self.metrics.active.dec()
                    self.metrics.requests.labels(version, str(status or "cancelled")).inc()
                    self.metrics.duration.labels(version).observe(elapsed_s)
                log.info(
                    "request_completed",
                    method=scope["method"],
                    path=scope["path"],
                    status=status,
                    latency_ms=round(elapsed_s * 1000, 3),
                )
