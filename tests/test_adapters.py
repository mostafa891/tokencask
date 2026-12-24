"""Tests for FastAPI, Django, Pure ASGI Middleware, and LLM Streaming/Budget adapters."""

from collections.abc import AsyncIterator, Iterator, MutableMapping
from types import SimpleNamespace
from typing import Annotated, Any

import django
import httpx
import pytest
from django.conf import settings
from django.http import HttpRequest, HttpResponse
from django.test import RequestFactory
from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from tokencask import (
    AsyncMemoryBackend,
    AsyncRateLimiter,
    MemoryBackend,
    RateLimiter,
    RateLimitResult,
)
from tokencask.adapters import (
    ASGIRateLimitMiddleware,
    RateLimitExceededError,
    async_token_budget,
    async_track_stream,
    token_budget,
    track_stream,
)
from tokencask.adapters.django import rate_limit
from tokencask.adapters.fastapi import RateLimit

if not settings.configured:
    settings.configure(DEBUG=True, SECRET_KEY="tokencask-test-secret", ALLOWED_HOSTS=["*"])
    django.setup()


# ---------------------------------------------------------------------------
# FastAPI Depends(RateLimit(...))
# ---------------------------------------------------------------------------


def test_fastapi_depends_headers_429_and_dynamic_cost() -> None:
    app = FastAPI()
    async_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=10.0, refill_rate=1e-6)
    sync_limiter = RateLimiter(MemoryBackend(), capacity=5.0, refill_rate=1e-6)

    async def dynamic_cost(request: Request) -> float:
        return float(request.headers.get("X-Cost", "2"))

    @app.get("/items")
    async def items(
        limit_res: Annotated[RateLimitResult, Depends(RateLimit(async_limiter, cost=dynamic_cost))],
    ) -> dict[str, float]:
        return {"remaining": limit_res.remaining}

    @app.get("/sync-limiter")
    def sync_ep(
        _: Annotated[RateLimitResult, Depends(RateLimit(sync_limiter, cost=2.0))],
    ) -> dict[str, bool]:
        return {"ok": True}

    with TestClient(app) as client:
        r1 = client.get("/items", headers={"X-Cost": "4", "X-Forwarded-For": "1.2.3.4"})
        assert r1.status_code == 200
        assert r1.headers["X-RateLimit-Limit"] == "10"
        assert r1.headers["X-RateLimit-Remaining"] == "6"
        assert int(r1.headers["X-RateLimit-Reset"]) >= 1
        assert "Retry-After" not in r1.headers

        # Changing X-Forwarded-For must NOT bypass rate limit by default (uses direct client host).
        r2 = client.get("/items", headers={"X-Cost": "6", "X-Forwarded-For": "9.9.9.9"})
        assert r2.status_code == 200
        assert r2.headers["X-RateLimit-Remaining"] == "0"

        r3 = client.get("/items", headers={"X-Cost": "1"})
        assert r3.status_code == 429
        assert r3.headers["X-RateLimit-Limit"] == "10"
        assert r3.headers["X-RateLimit-Remaining"] == "0"
        assert int(r3.headers["Retry-After"]) >= 1

        # Sync RateLimiter works inside FastAPI Depends too.
        assert client.get("/sync-limiter").status_code == 200
        assert client.get("/sync-limiter").status_code == 200
        assert client.get("/sync-limiter").status_code == 429


# ---------------------------------------------------------------------------
# Pure ASGI Middleware (works on StreamingResponse & non-HTTP scopes)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pure_asgi_middleware_streaming_and_lifespan() -> None:
    app = FastAPI()

    @app.get("/stream")
    async def stream_endpoint() -> StreamingResponse:
        async def gen() -> AsyncIterator[bytes]:
            yield b"chunk-1 "
            yield b"chunk-2"

        return StreamingResponse(gen(), media_type="text/plain")

    limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=4.0, refill_rate=1e-6)
    wrapped = ASGIRateLimitMiddleware(app, limiter, cost=2.0)

    # Non-HTTP scope (e.g., lifespan) passes through cleanly.
    sent_events: list[MutableMapping[str, Any]] = []
    lifespan_msgs = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])

    async def recv() -> MutableMapping[str, Any]:
        return next(lifespan_msgs)

    async def send(msg: MutableMapping[str, Any]) -> None:
        sent_events.append(msg)

    await wrapped({"type": "lifespan"}, recv, send)
    assert any(ev["type"] == "lifespan.startup.complete" for ev in sent_events)

    # Verify inner app's http.response.start dict is NOT mutated in-place.
    inner_start = {"type": "http.response.start", "status": 200, "headers": []}

    async def raw_app(scope: Any, r: Any, s: Any) -> None:
        await s(inner_start)
        await s({"type": "http.response.body", "body": b"ok", "more_body": False})

    captured: list[MutableMapping[str, Any]] = []

    async def cap_send(msg: MutableMapping[str, Any]) -> None:
        captured.append(msg)

    non_mutating_mw = ASGIRateLimitMiddleware(
        raw_app,
        AsyncRateLimiter(AsyncMemoryBackend(), capacity=5.0, refill_rate=1e-6),
        cost=1.0,
    )
    await non_mutating_mw({"type": "http", "client": ("127.0.0.1", 1234)}, recv, cap_send)
    assert inner_start["headers"] == []
    assert any(name == b"x-ratelimit-limit" for name, _ in captured[0]["headers"])

    transport = httpx.ASGITransport(app=wrapped)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.get("/stream")
        assert r1.status_code == 200
        assert r1.text == "chunk-1 chunk-2"
        assert r1.headers["x-ratelimit-limit"] == "4"
        assert r1.headers["x-ratelimit-remaining"] == "2"

        r2 = await client.get("/stream")
        assert r2.status_code == 200
        assert r2.headers["x-ratelimit-remaining"] == "0"

        r3 = await client.get("/stream")
        assert r3.status_code == 429
        assert r3.json() == {"detail": "Rate limit exceeded"}
        assert int(r3.headers["retry-after"]) >= 1


# ---------------------------------------------------------------------------
# Django @rate_limit (sync & async views)
# ---------------------------------------------------------------------------


def test_django_sync_view_and_misuse_error() -> None:
    rf = RequestFactory()
    sync_limiter = RateLimiter(MemoryBackend(), capacity=5.0, refill_rate=1e-6)
    async_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=5.0, refill_rate=1e-6)

    with pytest.raises(TypeError, match="synchronous Django view"):

        @rate_limit(async_limiter)
        def bad_sync_view(request: HttpRequest) -> HttpResponse:
            return HttpResponse("ok")

    async def async_cost(request: HttpRequest) -> float:
        return 1.0

    with pytest.raises(TypeError, match="synchronous Django view"):

        @rate_limit(sync_limiter, cost=async_cost)
        def bad_sync_cost_view(request: HttpRequest) -> HttpResponse:
            return HttpResponse("ok")

    @rate_limit(sync_limiter, cost=lambda req: float(req.GET.get("cost", "2")))
    def sync_view(request: HttpRequest) -> HttpResponse:
        return HttpResponse("hello")

    r1 = sync_view(rf.get("/?cost=3", REMOTE_ADDR="10.0.0.1"))
    assert r1.status_code == 200
    assert r1.headers["X-RateLimit-Limit"] == "5"
    assert r1.headers["X-RateLimit-Remaining"] == "2"

    r2 = sync_view(rf.get("/?cost=3", REMOTE_ADDR="10.0.0.1"))
    assert r2.status_code == 429
    assert r2.headers["X-RateLimit-Remaining"] == "2"
    assert int(r2.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
async def test_django_async_view() -> None:
    rf = RequestFactory()
    async_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=4.0, refill_rate=1e-6)

    @rate_limit(async_limiter, cost=2.0)
    async def async_view(request: HttpRequest) -> HttpResponse:
        return HttpResponse("async-ok")

    r1 = await async_view(rf.get("/", REMOTE_ADDR="10.0.0.2"))
    assert r1.status_code == 200
    assert r1.headers["X-RateLimit-Remaining"] == "2"

    r2 = await async_view(rf.get("/", REMOTE_ADDR="10.0.0.2"))
    assert r2.status_code == 200
    assert r2.headers["X-RateLimit-Remaining"] == "0"

    r3 = await async_view(rf.get("/", REMOTE_ADDR="10.0.0.2"))
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1


# ---------------------------------------------------------------------------
# LLM TokenBudget & Streaming Tracker
# ---------------------------------------------------------------------------


def test_llm_token_budget_and_sync_stream_reconcile() -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=100.0, refill_rate=1e-6, max_debt=50.0)

    # 1. Context manager reconciles actual < estimated.
    with token_budget(limiter, "llm:u1", estimated=40.0) as budget:
        assert budget.reservation is not None
        assert budget.reservation.remaining == pytest.approx(60.0, abs=1e-3)
        budget.record_actual(15.0)
    assert limiter.allow("llm:u1", cost=0.0).remaining == pytest.approx(85.0, abs=1e-3)

    # 2. Upstream failure automatically refunds reserved tokens.
    with (
        pytest.raises(RuntimeError, match="upstream 502"),
        token_budget(limiter, "llm:u1", estimated=30.0),
    ):
        raise RuntimeError("upstream 502")
    assert limiter.allow("llm:u1", cost=0.0).remaining == pytest.approx(85.0, abs=1e-3)

    # 3. Denied reservation raises RateLimitExceededError with full RateLimitResult.
    with (
        pytest.raises(RateLimitExceededError) as exc_info,
        token_budget(limiter, "llm:u1", estimated=95.0),
    ):
        pass
    assert exc_info.value.result.allowed is False
    assert exc_info.value.result.retry_after > 0.0

    # 4. Stream tracker reconciles OpenAI-like final chunk automatically.
    def fake_openai_stream() -> Iterator[Any]:
        yield SimpleNamespace(choices=[{"delta": "Hi"}], usage=None)
        yield SimpleNamespace(choices=[], usage=SimpleNamespace(total_tokens=25))

    chunks = list(track_stream(limiter, "llm:stream", fake_openai_stream(), estimated=60.0))
    assert len(chunks) == 2
    assert limiter.allow("llm:stream", cost=0.0).remaining == pytest.approx(75.0, abs=1e-3)

    # 5. Early break (GeneratorExit) must NOT grant a free 100% refund.
    def infinite_stream() -> Iterator[Any]:
        yield {"delta": "part-1"}
        yield {"delta": "part-2"}

    gen = track_stream(limiter, "llm:early", infinite_stream(), estimated=30.0)
    next(gen)
    gen.close()
    assert limiter.allow("llm:early", cost=0.0).remaining == pytest.approx(70.0, abs=1e-3)

    # 6. Eager validation on estimated & record_actual.
    with pytest.raises(ValueError, match="estimated"):
        token_budget(limiter, "llm:bad", estimated=-5.0)
    with pytest.raises(TypeError, match="finite number"):
        token_budget(limiter, "llm:bad", estimated=True)
    with (
        pytest.raises(ValueError, match="actual_tokens"),
        token_budget(limiter, "llm:bad2", estimated=10.0) as bad_budget,
    ):
        bad_budget.record_actual(float("nan"))


@pytest.mark.asyncio
async def test_llm_async_token_budget_and_anthropic_stream() -> None:
    limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=100.0, refill_rate=1e-6, max_debt=50.0)

    async with async_token_budget(limiter, "llm:a1", estimated=50.0) as budget:
        budget.record_actual(70.0)  # Over estimate -> extra 20 deducted.
    assert (await limiter.allow("llm:a1", cost=0.0)).remaining == pytest.approx(30.0, abs=1e-3)

    # Realistic split Anthropic events: input_tokens in message_start, output_tokens in message_delta.
    async def fake_anthropic_stream() -> AsyncIterator[dict[str, Any]]:
        yield {
            "type": "message_start",
            "message": {"usage": {"input_tokens": 12, "output_tokens": 1}},
        }
        yield {"type": "content_block_delta", "delta": "hello"}
        yield {"type": "message_delta", "usage": {"output_tokens": 8}}

    received = [
        c
        async for c in async_track_stream(
            limiter, "llm:astream", fake_anthropic_stream(), estimated=50.0
        )
    ]
    assert len(received) == 3
    assert (await limiter.allow("llm:astream", cost=0.0)).remaining == pytest.approx(80.0, abs=1e-3)

    # Early async close must NOT grant a free refund.
    async def partial_async_stream() -> AsyncIterator[dict[str, Any]]:
        yield {"delta": "chunk-1"}
        yield {"delta": "chunk-2"}

    agen = async_track_stream(limiter, "llm:aearly", partial_async_stream(), estimated=25.0)
    await agen.__anext__()
    await agen.aclose()
    assert (await limiter.allow("llm:aearly", cost=0.0)).remaining == pytest.approx(75.0, abs=1e-3)

    # Error mid-stream refunds the 40 reserved tokens.
    async def broken_stream() -> AsyncIterator[dict[str, Any]]:
        yield {"delta": "partial"}
        raise ConnectionResetError("stream aborted")

    with pytest.raises(ConnectionResetError, match="stream aborted"):
        async for _ in async_track_stream(
            limiter, "llm:broken", broken_stream(), estimated=40.0
        ):
            pass
    assert (await limiter.allow("llm:broken", cost=0.0)).remaining == pytest.approx(100.0, abs=1e-3)

    # Google Gemini usage_metadata + weighted tokens (output 4x input).
    async def fake_gemini_stream() -> AsyncIterator[Any]:
        yield SimpleNamespace(
            text="Hi ",
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=2),
        )
        yield SimpleNamespace(
            text="there",
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        )

    gemini_chunks = [
        c
        async for c in async_track_stream(
            limiter,
            "llm:gemini",
            fake_gemini_stream(),
            estimated=40.0,
            input_weight=1.0,
            output_weight=4.0,
        )
    ]
    assert len(gemini_chunks) == 2
    # Weighted cost = 10*1.0 + 5*4.0 = 30.0 -> 100 - 30 = 70.0 remaining.
    assert (await limiter.allow("llm:gemini", cost=0.0)).remaining == pytest.approx(70.0, abs=1e-3)
