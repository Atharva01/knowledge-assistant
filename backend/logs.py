"""Structured logs with a request id.

One JSON object per line (LOG_FORMAT=json, the default; LOG_FORMAT=text for a readable console): time, level, logger, message, the
request id of the request being served, and whatever fields a call added with `extra={...}`. Every request gets an id (or keeps a
well-formed inbound X-Request-ID), returns it in the X-Request-ID header and stores it on the run's trace row, so a log line, a failed
response and `GET /runs/{id}` can be joined on it. An exception is logged as its class and where it happened, never its message:
messages can carry secrets or document text."""
import json
import logging
import os
import re
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from traceback import extract_tb

from starlette.datastructures import Headers, MutableHeaders

from app import settings
from backend.metrics import observe_request

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
VALID_ID = re.compile(r"[A-Za-z0-9._-]{8,64}")  # anything else is replaced: an id is written into logs and headers
STANDARD = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}
QUIET_ROUTES = {"/health", "/ready", "/metrics"}  # polled by the platform every few seconds: access lines only at DEBUG

log = logging.getLogger(__name__)


class Formatter(logging.Formatter):
    def __init__(self, as_json: bool):
        super().__init__()
        self.as_json = as_json

    def format(self, record: logging.LogRecord) -> str:
        fields = {k: v for k, v in record.__dict__.items() if k not in STANDARD and not k.startswith("_")}
        if record.exc_info and record.exc_info[0] is not None:
            fields["exc_type"] = record.exc_info[0].__name__
            fields["where"] = [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in extract_tb(record.exc_info[2])[-3:]]
        when = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds")
        rid = request_id_var.get()
        if self.as_json:
            head = {"ts": when, "level": record.levelname, "logger": record.name, "msg": record.getMessage(), "request_id": rid}
            return json.dumps(head | fields, default=str)
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        return f"{when} {record.levelname} {record.name} [{rid or '-'}] {record.getMessage()} {extra}".rstrip()


def configure() -> None:
    """Send every log line (the app's, the libraries', uvicorn's) through one handler in the chosen format."""
    handler = logging.StreamHandler()
    handler.setFormatter(Formatter(settings.LOG_FORMAT == "json"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.LOG_LEVEL)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()  # uvicorn's own handler would print a second, differently shaped line
    logging.getLogger("uvicorn.access").disabled = True  # replaced by the "request" line below, which has the request id and user


class RequestContext:
    """Plain ASGI, so a streaming /chat answer is never buffered: gives each request an id, returns it in X-Request-ID and
    writes one "request" line when the response has been sent (for /chat that is when the stream ends)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        inbound = Headers(scope=scope).get("x-request-id", "")
        rid = inbound if VALID_ID.fullmatch(inbound) else uuid.uuid4().hex
        token = request_id_var.set(rid)
        started, status = time.perf_counter(), 500

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["x-request-id"] = rid
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")  # the route template, so ids in the path do not make endless variants
            level = logging.DEBUG if route in QUIET_ROUTES and status < 500 else logging.ERROR if status >= 500 else logging.INFO
            log.log(level, "request", extra={
                "method": scope["method"], "route": route, "path": scope["path"], "status": status,
                "duration_ms": round((time.perf_counter() - started) * 1000), "user_id": scope.get("state", {}).get("user_id"),
                "client": (scope.get("client") or ("-",))[0],
            })
            observe_request(scope["method"], route, status, time.perf_counter() - started)
            request_id_var.reset(token)
