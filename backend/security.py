"""Admin key check, rate limiting and request logging."""
from __future__ import annotations

import hashlib
import hmac
import logging
import time
import uuid
from collections import deque
from threading import Lock

from fastapi import HTTPException, Request, status

logger = logging.getLogger("ipo.api")


def require_admin(request: Request) -> None:
    """Accept only requests with the right X-API-Key header."""
    expected = request.app.state.settings.admin_api_key
    if not expected:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Admin actions are switched off because ADMIN_API_KEY is not set.",
        )
    supplied = request.headers.get("X-API-Key", "")
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or wrong API key.")


class SlidingWindowLimiter:
    """In-memory limiter. It counts per process, which fits a single small instance."""

    def __init__(self, max_clients: int = 10_000):
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()
        self._max_clients = max_clients

    def check(self, key: str, limit: int, window: float = 60.0) -> float | None:
        """Return None if allowed, otherwise the seconds to wait."""
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > self._max_clients:
                self._hits = {k: v for k, v in self._hits.items() if v and now - v[-1] < window}
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                return window - (now - hits[0])
            hits.append(now)
        return None


def client_key(request: Request) -> str:
    """A short hash of the client address, so raw addresses are never kept."""
    address = request.client.host if request.client else "unknown"
    if request.app.state.settings.trust_proxy_headers:
        forwarded = request.headers.get("X-Forwarded-For", "")
        address = forwarded.split(",")[0].strip() or address
    return hashlib.sha256(address.encode()).hexdigest()[:16]


def rate_limit(setting: str, bucket: str):
    """Dependency factory: limit one group of endpoints per client and minute."""

    def dependency(request: Request) -> None:
        limit = getattr(request.app.state.settings, setting)
        wait = request.app.state.limiter.check(f"{bucket}:{client_key(request)}", limit)
        if wait is not None:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                "Too many requests. Please wait a moment and try again.",
                headers={"Retry-After": str(int(wait) + 1)},
            )

    return dependency


async def log_requests(request: Request, call_next):
    """Log method, path, status and duration. Bodies, queries and addresses are left out."""
    request_id = uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    started = time.perf_counter()
    response = await call_next(request)
    duration = (time.perf_counter() - started) * 1000
    logger.info(
        "%s %s %s -> %d in %.0f ms",
        request_id, request.method, request.url.path, response.status_code, duration,
    )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response
