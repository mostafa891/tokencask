"""FastAPI dependency adapter for TokenCask."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable

from fastapi import HTTPException, Request, Response

from tokencask.adapters._headers import build_rate_limit_headers
from tokencask.core.limiter import AsyncRateLimiter, RateLimiter
from tokencask.core.models import RateLimitResult


def default_ip_key(request: Request) -> str:
    """Extracts the direct client IP without trusting `X-Forwarded-For` by default."""
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


async def _resolve_key(
    key_func: Callable[[Request], str | Awaitable[str]],
    request: Request,
) -> str:
    resolved = key_func(request)
    if inspect.isawaitable(resolved):
        return await resolved
    return resolved


async def _resolve_cost(
    cost: float | Callable[[Request], float | Awaitable[float]],
    request: Request,
) -> float:
    if callable(cost):
        resolved = cost(request)
        if inspect.isawaitable(resolved):
            return float(await resolved)
        return float(resolved)
    return float(cost)


class RateLimit:
    """FastAPI dependency enforcing rate limits and injecting `X-RateLimit-*` headers.

    Note: Returning a custom `JSONResponse` or `StreamingResponse` directly from an endpoint
    bypasses FastAPI's injected `Response.headers`; use `ASGIRateLimitMiddleware` for those.
    """

    def __init__(
        self,
        limiter: AsyncRateLimiter | RateLimiter,
        *,
        cost: float | Callable[[Request], float | Awaitable[float]] = 1.0,
        key_func: Callable[[Request], str | Awaitable[str]] = default_ip_key,
    ) -> None:
        self.limiter = limiter
        self.cost = cost
        self.key_func = key_func

    async def __call__(self, request: Request, response: Response) -> RateLimitResult:
        key = await _resolve_key(self.key_func, request)
        cost_val = await _resolve_cost(self.cost, request)

        if isinstance(self.limiter, AsyncRateLimiter):
            result = await self.limiter.allow(key, cost=cost_val)
        else:
            result = self.limiter.allow(key, cost=cost_val)

        headers = build_rate_limit_headers(result)
        if not result.allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers=headers,
            )

        for header_name, header_val in headers.items():
            response.headers[header_name] = header_val
        return result
