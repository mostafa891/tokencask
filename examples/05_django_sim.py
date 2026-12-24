"""Simulator 05: Django Sync & Async Views with @rate_limit Decorator.

Run:
    uv run python examples/05_django_sim.py
"""

from __future__ import annotations

import asyncio

import django
from django.conf import settings
from django.http import HttpRequest, HttpResponse
from django.test import RequestFactory

from tokencask import AsyncMemoryBackend, AsyncRateLimiter, MemoryBackend, RateLimiter
from tokencask.adapters.django import rate_limit

if not settings.configured:
    settings.configure(DEBUG=True, SECRET_KEY="sim-secret", ALLOWED_HOSTS=["*"])
    django.setup()

sync_limiter = RateLimiter(MemoryBackend(), capacity=5.0, refill_rate=1.0)
async_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=4.0, refill_rate=1.0)


@rate_limit(sync_limiter, cost=2.0)
def sync_view(request: HttpRequest) -> HttpResponse:
    return HttpResponse("sync-ok")


@rate_limit(async_limiter, cost=2.0)
async def async_view(request: HttpRequest) -> HttpResponse:
    return HttpResponse("async-ok")


async def main() -> None:
    rf = RequestFactory()

    print("=== 1) Django Sync View ===")
    for i in range(1, 5):
        resp = sync_view(rf.get("/sync", REMOTE_ADDR="10.10.0.1"))
        print(
            f"Sync {i}: status={resp.status_code}, "
            f"Remaining={resp.headers['X-RateLimit-Remaining']}, "
            f"Retry-After={resp.headers.get('Retry-After')}"
        )

    print("\n=== 2) Django Async View ===")
    for i in range(1, 4):
        resp = await async_view(rf.get("/async", REMOTE_ADDR="10.10.0.2"))
        print(
            f"Async {i}: status={resp.status_code}, "
            f"Remaining={resp.headers['X-RateLimit-Remaining']}, "
            f"Retry-After={resp.headers.get('Retry-After')}"
        )


if __name__ == "__main__":
    asyncio.run(main())
