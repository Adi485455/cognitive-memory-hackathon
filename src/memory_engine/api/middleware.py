"""Optional X-API-Key authentication and in-memory rate limiting middleware."""

from __future__ import annotations

import hmac
import math
import os
import time
from collections import defaultdict, deque
from threading import RLock

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware


PUBLIC_PATHS = frozenset({"/", "/health"})


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by API key or client IP."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        """Clear all tracked request timestamps."""
        with self._lock:
            self._buckets.clear()

    def check(
        self,
        key: str,
        *,
        max_requests: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        """Record a request if under limit; return (allowed, retry_after_seconds)."""
        if max_requests <= 0 or window_seconds <= 0:
            return True, 0

        now = time.monotonic()
        cutoff = now - window_seconds

        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                retry_after = max(1, math.ceil(window_seconds - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            return True, 0


_rate_limiter = InMemoryRateLimiter()


def get_rate_limiter() -> InMemoryRateLimiter:
    """Return the process-wide rate limiter."""
    return _rate_limiter


def _configured_api_keys() -> tuple[str, ...]:
    raw = os.getenv("MEMORY_API_KEYS", "")
    return tuple(k.strip() for k in raw.split(",") if k.strip())


def _is_valid_api_key(provided: str, configured: tuple[str, ...]) -> bool:
    return any(hmac.compare_digest(provided, expected) for expected in configured)


class AuthAndRateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce optional X-API-Key auth and per-key/per-IP rate limiting."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path in PUBLIC_PATHS:
            return await call_next(request)

        configured_keys = _configured_api_keys()
        api_key = request.headers.get("X-API-Key", "").strip()

        if configured_keys:
            if not api_key or not _is_valid_api_key(api_key, configured_keys):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing API key"},
                )
            rate_key = f"key:{api_key}"
        else:
            forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            client_ip = forwarded or (request.client.host if request.client else "unknown")
            rate_key = f"ip:{client_ip}"

        max_requests = int(os.getenv("MEMORY_RATE_LIMIT_REQUESTS", "120"))
        window_seconds = int(os.getenv("MEMORY_RATE_LIMIT_WINDOW_SECONDS", "60"))

        allowed, retry_after = _rate_limiter.check(
            rate_key,
            max_requests=max_requests,
            window_seconds=window_seconds,
        )
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)
