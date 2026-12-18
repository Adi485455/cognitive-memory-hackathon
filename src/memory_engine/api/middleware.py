"""Optional X-API-Key authentication and in-memory rate limiting middleware."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
from collections import defaultdict, deque
from threading import RLock

from fastapi import Request
from fastapi.responses import JSONResponse, Response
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


def configured_idempotency_ttl_seconds() -> int:
    value = int(os.getenv("MEMORY_IDEMPOTENCY_TTL_SECONDS", "86400"))
    if value < 1:
        raise ValueError("MEMORY_IDEMPOTENCY_TTL_SECONDS must be at least 1.")
    return value


class IdempotencyMiddleware(BaseHTTPMiddleware):
    """Persist and replay Idempotency-Key responses for POST/PATCH/DELETE writes."""

    WRITE_METHODS = frozenset({"POST", "PATCH", "DELETE"})

    async def dispatch(self, request: Request, call_next):
        if request.method not in self.WRITE_METHODS:
            return await call_next(request)

        key = request.headers.get("Idempotency-Key", "").strip()
        if not key:
            return await call_next(request)

        from memory_engine.api.dependencies import get_memory_service

        # Respect dependency overrides in tests if configured on the FastAPI app.
        override = request.app.dependency_overrides.get(get_memory_service)
        service = override() if override is not None else get_memory_service()
        repo = getattr(service, "repository", None)
        get_rec = getattr(repo, "get_idempotency_record", None)
        save_rec = getattr(repo, "save_idempotency_record", None)
        if get_rec is None or save_rec is None:
            return await call_next(request)

        body_bytes = await request.body()
        req_hash = hashlib.sha256(body_bytes).hexdigest()
        path = request.url.path

        existing = get_rec(key, request.method, path)
        if existing is not None:
            if existing["request_hash"] != req_hash:
                return JSONResponse(
                    status_code=422,
                    content={"detail": "Idempotency-Key reused with a different request payload"},
                )
            return JSONResponse(
                status_code=int(existing["status_code"]),
                content=json.loads(existing["response_json"]),
                headers={"Idempotency-Replayed": "true"},
            )

        response = await call_next(request)
        resp_body = b"".join([chunk async for chunk in response.body_iterator])
        if 200 <= response.status_code < 500:
            try:
                json.loads(resp_body.decode("utf-8"))
                save_rec(
                    key,
                    request.method,
                    path,
                    request_hash=req_hash,
                    status_code=response.status_code,
                    response_json=resp_body.decode("utf-8"),
                    ttl_seconds=configured_idempotency_ttl_seconds(),
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

        return Response(
            content=resp_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )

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


def configured_idempotency_ttl_seconds() -> int:
    value = int(os.getenv("MEMORY_IDEMPOTENCY_TTL_SECONDS", "86400"))
    if value < 1:
        raise ValueError("MEMORY_IDEMPOTENCY_TTL_SECONDS must be at least 1.")
    return value


class IdempotencyMiddleware(BaseHTTPMiddleware):
    """Persist and replay Idempotency-Key responses for POST/PATCH/DELETE writes."""

    WRITE_METHODS = frozenset({"POST", "PATCH", "DELETE"})

    async def dispatch(self, request: Request, call_next):
        if request.method not in self.WRITE_METHODS:
            return await call_next(request)

        key = request.headers.get("Idempotency-Key", "").strip()
        if not key:
            return await call_next(request)

        from memory_engine.api.dependencies import get_memory_service

        # Respect dependency overrides in tests if configured on the FastAPI app.
        override = request.app.dependency_overrides.get(get_memory_service)
        service = override() if override is not None else get_memory_service()
        repo = getattr(service, "repository", None)
        get_rec = getattr(repo, "get_idempotency_record", None)
        save_rec = getattr(repo, "save_idempotency_record", None)
        if get_rec is None or save_rec is None:
            return await call_next(request)

        body_bytes = await request.body()
        req_hash = hashlib.sha256(body_bytes).hexdigest()
        path = request.url.path

        existing = get_rec(key, request.method, path)
        if existing is not None:
            if existing["request_hash"] != req_hash:
                return JSONResponse(
                    status_code=422,
                    content={"detail": "Idempotency-Key reused with a different request payload"},
                )
            return JSONResponse(
                status_code=int(existing["status_code"]),
                content=json.loads(existing["response_json"]),
                headers={"Idempotency-Replayed": "true"},
            )

        response = await call_next(request)
        resp_body = b"".join([chunk async for chunk in response.body_iterator])
        if 200 <= response.status_code < 500:
            try:
                json.loads(resp_body.decode("utf-8"))
                save_rec(
                    key,
                    request.method,
                    path,
                    request_hash=req_hash,
                    status_code=response.status_code,
                    response_json=resp_body.decode("utf-8"),
                    ttl_seconds=configured_idempotency_ttl_seconds(),
                )
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

        return Response(
            content=resp_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )
