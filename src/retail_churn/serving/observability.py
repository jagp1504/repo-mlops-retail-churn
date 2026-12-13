"""Request correlation and structured access logs for the API (serving only).

Kept out of retail_churn.logging_setup on purpose: that module is part of the frozen training
identity (training/identity.py), and API logging must not change it.
"""
import contextvars
import json
import logging
import re
import sys
import time
import uuid

from starlette.datastructures import MutableHeaders

from retail_churn.logging_setup import JsonFormatter

REQUEST_ID_HEADER = "X-Request-ID"
VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{8,64}")
# Probes run every few seconds; they are logged at DEBUG so INFO logs stay readable.
QUIET_ROUTES = {"/health", "/health/live", "/health/ready"}

# Set per HTTP request; asyncio and Starlette thread pools copy it into worker threads.
request_id_var = contextvars.ContextVar("request_id", default=None)

access_log = logging.getLogger("serving.access")


class RequestJsonFormatter(JsonFormatter):
    """Same JSON schema as the pipeline, plus the request ID when one is active."""

    def format(self, record):
        line = super().format(record)
        request_id = request_id_var.get()
        if request_id is None:
            return line
        return json.dumps({**json.loads(line), "request_id": request_id})


def configure_serving_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(RequestJsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    # Uvicorn installs plain-text handlers: route its server logs to the JSON root handler and
    # silence its access log (the API emits its own structured http_request event instead).
    for name in ("uvicorn", "uvicorn.error"):
        server = logging.getLogger(name)
        server.handlers.clear()
        server.propagate = True
    uvicorn_access = logging.getLogger("uvicorn.access")
    uvicorn_access.handlers.clear()
    uvicorn_access.propagate = False
    uvicorn_access.disabled = True


def incoming_request_id(scope):
    for name, value in scope.get("headers", []):
        if name == b"x-request-id":
            candidate = value.decode("latin-1")
            return candidate if VALID_REQUEST_ID.fullmatch(candidate) else None
    return None


class RequestContextMiddleware:
    """Pure ASGI middleware: request ID in context, response header and one access event."""

    def __init__(self, app, model_version, metrics=None):
        self.app = app
        self.model_version = model_version
        self.metrics = metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = incoming_request_id(scope) or str(uuid.uuid4())
        token = request_id_var.set(request_id)
        started, status = time.perf_counter(), 500

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).append(REQUEST_ID_HEADER, request_id)
            await send(message)

        if self.metrics:
            self.metrics.in_progress.inc()
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            seconds = time.perf_counter() - started
            route = scope.get("route")
            # Route template only: raw paths could carry identifiers.
            template = getattr(route, "path", None) or "unmatched"
            if self.metrics:
                self.metrics.in_progress.dec()
                self.metrics.request(scope["method"], template, status, seconds)
            level = logging.DEBUG if template in QUIET_ROUTES else logging.INFO
            access_log.log(level, "http_request", extra={"context": {
                "method": scope["method"], "route": template, "status": status,
                "duration_ms": round(seconds * 1000, 3), "model_version": self.model_version()}})
            request_id_var.reset(token)
