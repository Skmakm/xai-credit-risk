"""Structured JSON logging, request IDs and Prometheus metrics."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import datetime, timezone

from fastapi import Request, Response
from prometheus_client import Counter, Histogram

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# ── Metrics (module-level: one process-wide registry) ────────────────
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests by route template and status code",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Request latency by route template",
    ["route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
DECISIONS = Counter(
    "credit_decisions_total", "Scored applicants by decision", ["decision"]
)
DEFAULT_PROBABILITY = Histogram(
    "credit_default_probability",
    "Distribution of predicted default probabilities (score drift signal)",
    buckets=tuple(round(0.05 * i, 2) for i in range(1, 21)),
)


# ── Logging ──────────────────────────────────────────────────────────
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


logger = logging.getLogger("credit_api")


def configure_logging(level: str = "INFO") -> None:
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False


def log_event(msg: str, **fields: object) -> None:
    logger.info(msg, extra={"extra_fields": fields})


# ── Middleware ───────────────────────────────────────────────────────
async def request_context_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    token = request_id_var.set(rid)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
    finally:
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        template = getattr(route, "path", "unmatched")
        HTTP_REQUESTS.labels(request.method, template, str(status)).inc()
        HTTP_LATENCY.labels(template).observe(elapsed)
        if template != "/metrics":
            log_event(
                "request",
                method=request.method,
                route=template,
                status=status,
                latency_ms=round(elapsed * 1000, 2),
            )
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{elapsed * 1000:.2f}"
    return response
