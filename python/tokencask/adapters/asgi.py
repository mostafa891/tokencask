"""Zero-dependency Pure ASGI 3.0 middleware (FastAPI, Starlette, Litestar, Quart, Django ASGI)."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from tokencask.adapters._headers import build_rate_limit_headers
from tokencask.core.limiter import AsyncRateLimiter, RateLimiter

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_RATE_LIMIT_BODY = b'{"detail":"Rate limit exceeded"}'


def default_asgi_ip_key(scope: Scope) -> str:
    """Extracts client host from ASGI `scope['client']` without trusting `X-Forwarded-For`."""
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client and client[0]:
        return str(client[0])
    return "unknown"


async def _resolve_scope_key(
    key_func: Callable[[Scope], str | Awaitable[str]],
    scope: Scope,
) -> str:
    resolved = key_func(scope)
    if inspect.isawaitable(resolved):
        return await resolved
    return resolved


async def _resolve_scope_cost(
    cost: float | Callable[[Scope], float | Awaitable[float]],
    scope: Scope,
) -> float:
    if callable(cost):
        resolved = cost(scope)
        if inspect.isawaitable(resolved):
            return float(await resolved)
        return float(resolved)
    return float(cost)


class ASGIRateLimitMiddleware:
    """Framework-agnostic ASGI 3.0 middleware that injects headers even on StreamingResponse."""

    def __init__(
        self,
        app: ASGIApp,
        limiter: AsyncRateLimiter | RateLimiter,
        *,
        cost: float | Callable[[Scope], float | Awaitable[float]] = 1.0,
        key_func: Callable[[Scope], str | Awaitable[str]] = default_asgi_ip_key,
    ) -> None:
        self.app = app
        self.limiter = limiter
        self.cost = cost
        self.key_func = key_func

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        key = await _resolve_scope_key(self.key_func, scope)
        cost_val = await _resolve_scope_cost(self.cost, scope)

        if isinstance(self.limiter, AsyncRateLimiter):
            result = await self.limiter.allow(key, cost=cost_val)
        else:
            result = self.limiter.allow(key, cost=cost_val)

        headers = build_rate_limit_headers(result)
        if not result.allowed:
            raw_headers: list[tuple[bytes, bytes]] = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(_RATE_LIMIT_BODY)).encode("ascii")),
                *((k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers.items()),
            ]
            await send({"type": "http.response.start", "status": 429, "headers": raw_headers})
            await send({"type": "http.response.body", "body": _RATE_LIMIT_BODY, "more_body": False})
            return

        async def send_with_headers(message: Message) -> None:
            if message.get("type") == "http.response.start":
                resp_headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                existing = {name.lower() for name, _ in resp_headers}
                for k, v in headers.items():
                    name_b = k.lower().encode("latin-1")
                    if name_b not in existing:
                        resp_headers.append((name_b, v.encode("latin-1")))
                message = {**message, "headers": resp_headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
