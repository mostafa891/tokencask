"""Shared HTTP header formatting for TokenCask framework adapters."""

from __future__ import annotations

import math

from tokencask.core.models import RateLimitResult

_MAX_HEADER_SECONDS = 315_360_000


def _safe_ceil(value: float, minimum: int) -> int:
    if not math.isfinite(value):
        return _MAX_HEADER_SECONDS if value > 0 else minimum
    return max(minimum, math.ceil(value))


def build_rate_limit_headers(result: RateLimitResult) -> dict[str, str]:
    """Builds standard `X-RateLimit-*` headers and `Retry-After` on rejection."""
    headers: dict[str, str] = {
        "X-RateLimit-Limit": str(int(result.limit)),
        "X-RateLimit-Remaining": str(max(0, int(result.remaining))),
        "X-RateLimit-Reset": str(_safe_ceil(result.reset_after, 0)),
    }
    if not result.allowed:
        headers["Retry-After"] = str(_safe_ceil(result.retry_after, 1))
    return headers
