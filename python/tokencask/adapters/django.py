"""Django decorator adapter supporting both synchronous and asynchronous views."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar, cast

from django.http import HttpRequest, HttpResponse

from tokencask.adapters._headers import build_rate_limit_headers
from tokencask.core.limiter import AsyncRateLimiter, RateLimiter

_F = TypeVar("_F", bound=Callable[..., Any])


def default_django_ip_key(request: HttpRequest) -> str:
    """Extracts `REMOTE_ADDR` directly without trusting `X-Forwarded-For` by default."""
    remote = request.META.get("REMOTE_ADDR")
    return str(remote) if remote else "unknown"


def _resolve_sync_arg(
    value: Any,
    request: HttpRequest,
) -> Any:
    if callable(value):
        resolved = value(request)
        if inspect.isawaitable(resolved):
            if inspect.iscoroutine(resolved):
                resolved.close()
            raise TypeError("Async cost/key_func cannot be used with a synchronous Django view")
        return resolved
    return value


async def _resolve_async_arg(
    value: Any,
    request: HttpRequest,
) -> Any:
    if callable(value):
        resolved = value(request)
        if inspect.isawaitable(resolved):
            return await resolved
        return resolved
    return value


def rate_limit(
    limiter: AsyncRateLimiter | RateLimiter,
    *,
    cost: float | Callable[[HttpRequest], float | Awaitable[float]] = 1.0,
    key_func: Callable[[HttpRequest], str | Awaitable[str]] = default_django_ip_key,
) -> Callable[[_F], _F]:
    """Decorator enforcing TokenCask rate limits on sync or async Django views."""

    def decorator(view_func: _F) -> _F:
        is_async_view = inspect.iscoroutinefunction(view_func)
        if not is_async_view:
            if isinstance(limiter, AsyncRateLimiter):
                raise TypeError("AsyncRateLimiter cannot be used with a synchronous Django view")
            if inspect.iscoroutinefunction(cost) or inspect.iscoroutinefunction(key_func):
                raise TypeError(
                    "Async cost/key_func cannot be used with a synchronous Django view"
                )

        if is_async_view:

            @functools.wraps(view_func)
            async def async_wrapper(
                request: HttpRequest,
                *args: Any,
                **kwargs: Any,
            ) -> HttpResponse:
                key = str(await _resolve_async_arg(key_func, request))
                cost_val = float(await _resolve_async_arg(cost, request))

                if isinstance(limiter, AsyncRateLimiter):
                    result = await limiter.allow(key, cost=cost_val)
                else:
                    result = limiter.allow(key, cost=cost_val)

                headers = build_rate_limit_headers(result)
                if not result.allowed:
                    return HttpResponse("Rate limit exceeded", status=429, headers=headers)

                response: HttpResponse = await view_func(request, *args, **kwargs)
                for header_name, header_val in headers.items():
                    response.headers[header_name] = header_val
                return response

            return cast(_F, async_wrapper)

        sync_limiter = cast(RateLimiter, limiter)

        @functools.wraps(view_func)
        def sync_wrapper(
            request: HttpRequest,
            *args: Any,
            **kwargs: Any,
        ) -> HttpResponse:
            key = str(_resolve_sync_arg(key_func, request))
            cost_val = float(_resolve_sync_arg(cost, request))
            result = sync_limiter.allow(key, cost=cost_val)

            headers = build_rate_limit_headers(result)
            if not result.allowed:
                return HttpResponse("Rate limit exceeded", status=429, headers=headers)

            response: HttpResponse = view_func(request, *args, **kwargs)
            for header_name, header_val in headers.items():
                response.headers[header_name] = header_val
            return response

        return cast(_F, sync_wrapper)

    return decorator
