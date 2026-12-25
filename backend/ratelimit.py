"""Per-client request rate limiting: the wall in front of the app's own quotas.

Cloudflare's free plan allows one rate limiting rule for the whole zone, so the per-route limits have to live
here. Each request is charged to a token bucket named after the kind of route it hits (auth, chat, upload,
everything else) and keyed by the client address uvicorn resolved, which behind the tunnel is the real visitor
(see FORWARDED_ALLOW_IPS). Buckets refill continuously at a fixed rate, so a burst may spend a minute's
allowance at once and no more.

In memory on purpose. The app runs as one process (Chroma has one writer, the ingest lock is in memory), so a
dict is consistent; a restart resetting the counters costs an attacker a restart they cannot trigger; and the
table is swept and capped, so a spray from many addresses cannot grow it without bound.

Quotas (backend/quota.py) still decide how much a *logged-in user* may spend per day. This decides how fast
*one address* may ask, before any of that is reached.
"""
import logging
import math
import time
from dataclasses import dataclass

from starlette.responses import JSONResponse

from app import settings
from backend import audit, metrics

log = logging.getLogger(__name__)

# Routes are charged by name, so one endpoint's flood cannot lock a visitor out of the rest of the app.
ROUTES = {
    "auth": {("POST", "/auth/login"), ("POST", "/auth/signup"), ("POST", "/auth/refresh"), ("POST", "/auth/logout"),
             ("POST", "/auth/google"), ("GET", "/auth/google/nonce")},
    "chat": {("POST", "/chat"), ("POST", "/ask")},
    "upload": {("POST", "/documents")},
}
# Liveness probes are polled by the platform (and by a tunnel), so limiting them would turn a limit into an outage.
EXEMPT = {("GET", "/health"), ("GET", "/ready")}

PRUNE_AFTER = 120.0  # a bucket idle this long has refilled completely, so its entry carries no information
SWEEP_EVERY = 30.0
MAX_ENTRIES = 50_000  # a spray of addresses past this resets the table instead of growing memory without bound
LOG_EVERY = 60.0  # at most one security event per (bucket, client) per minute, so a flood cannot flood the log


def bucket_for(method: str, path: str) -> str:
    """The 'auth' | 'chat' | 'upload' | 'default' bucket a request is charged to."""
    for name, routes in ROUTES.items():
        if (method, path) in routes:
            return name
    return "default"


@dataclass
class _Bucket:
    tokens: float  # requests left, refilled continuously
    updated: float  # monotonic time the bucket was last refilled
    logged: float = -math.inf  # monotonic time of the last security event for this bucket; -inf means the first block always logs


class Limiter:
    """A token bucket per (bucket name, client). `per_minute <= 0` means unlimited, like the QUOTA_* settings."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _Bucket] = {}
        self._next_sweep = 0.0

    def take(self, name: str, client: str, per_minute: int, now: float | None = None) -> tuple[bool, int, bool]:
        """Charge one request. Returns (allowed, retry_after_seconds, should_log)."""
        if per_minute <= 0:  # unlimited: nothing to count
            return True, 0, False
        now = time.monotonic() if now is None else now
        self._maybe_sweep(now)
        rate = per_minute / 60.0  # requests per second
        key = (name, client)
        bucket = self._entries.get(key)
        if bucket is None:
            bucket = self._entries[key] = _Bucket(tokens=float(per_minute), updated=now)
        else:
            bucket.tokens = min(float(per_minute), bucket.tokens + (now - bucket.updated) * rate)
            bucket.updated = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0, False
        retry_after = max(1, math.ceil((1.0 - bucket.tokens) / rate))
        should_log = now - bucket.logged >= LOG_EVERY
        if should_log:
            bucket.logged = now
        return False, retry_after, should_log

    def _maybe_sweep(self, now: float) -> None:
        if now < self._next_sweep:
            return
        self._next_sweep = now + SWEEP_EVERY
        stale = [k for k, b in self._entries.items() if b.updated < now - PRUNE_AFTER]
        for key in stale:
            del self._entries[key]
        if len(self._entries) > MAX_ENTRIES:  # a distributed flood: forget everyone rather than grow without bound
            log.warning("rate limiter table reset", extra={"entries": len(self._entries)})
            self._entries.clear()

    def reset(self) -> None:
        """Forget every count (tests, and an operator who wants to lift a limit early)."""
        self._entries.clear()
        self._next_sweep = 0.0

    def size(self) -> int:
        return len(self._entries)


limiter = Limiter()


class RateLimit:
    """Plain ASGI, so a refused request costs no body read and a streaming /chat answer is never buffered.
    Registered inside backend.logs.RequestContext, so a refusal still carries an X-Request-ID and a request line."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not settings.RATE_LIMIT_ENABLED:
            return await self.app(scope, receive, send)
        method, path = scope.get("method", ""), scope.get("path", "")
        if (method, path) in EXEMPT:
            return await self.app(scope, receive, send)
        name = bucket_for(method, path)
        client = (scope.get("client") or ("-",))[0]
        allowed, retry_after, should_log = limiter.take(name, client, settings.RATE_LIMIT_PER_MINUTE[name])
        if allowed:
            return await self.app(scope, receive, send)
        metrics.rate_limited.labels(name).inc()
        if should_log:
            audit.event("rate_limit.exceeded", logging.WARNING, bucket=name, client=client, retry_after=retry_after)
        response = JSONResponse(
            {"detail": f"Too many requests. Try again in {retry_after} seconds."},
            status_code=429,
            headers={"Retry-After": str(retry_after)},
        )
        return await response(scope, receive, send)
