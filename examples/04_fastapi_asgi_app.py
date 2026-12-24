"""Simulator 04: FastAPI Route Dependency + Streaming Pure ASGI Middleware.

Run in-process simulation:
    uv run python examples/04_fastapi_asgi_app.py

Or serve with uvicorn:
    uv run uvicorn examples.04_fastapi_asgi_app:asgi_app --reload
"""

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse

from tokencask import AsyncMemoryBackend, AsyncRateLimiter, RateLimitResult
from tokencask.adapters import ASGIRateLimitMiddleware
from tokencask.adapters.fastapi import RateLimit

app = FastAPI(title="TokenCask Demo API")
route_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=10.0, refill_rate=1.0)
global_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=6.0, refill_rate=1.0)


def cost_from_header(request: Request) -> float:
    return float(request.headers.get("X-Cost", "3"))


@app.get("/api/chat")
async def chat_endpoint(
    limit: Annotated[RateLimitResult, Depends(RateLimit(route_limiter, cost=cost_from_header))],
) -> dict[str, float]:
    return {"remaining_tokens": round(limit.remaining, 2)}


@app.get("/api/stream")
async def stream_endpoint() -> StreamingResponse:
    async def chunks() -> AsyncIterator[bytes]:
        yield b"data: hello\n\n"
        yield b"data: world\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


# Wrap the entire FastAPI app so even StreamingResponse receives X-RateLimit-* headers.
asgi_app = ASGIRateLimitMiddleware(app, global_limiter, cost=2.0)


async def simulate() -> None:
    transport = httpx.ASGITransport(app=asgi_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://demo") as client:
        print("=== 1) /api/chat (Depends(RateLimit) with dynamic cost) ===")
        for idx, cost in enumerate(("4", "4", "4"), start=1):
            resp = await client.get("/api/chat", headers={"X-Cost": cost})
            print(
                f"Call {idx} (cost={cost}): status={resp.status_code} | "
                f"X-RateLimit-Remaining={resp.headers.get('X-RateLimit-Remaining')} | "
                f"Retry-After={resp.headers.get('Retry-After')}"
            )

        print("\n=== 2) /api/stream (Pure ASGI Middleware on StreamingResponse) ===")
        for idx in range(1, 3):
            resp = await client.get("/api/stream")
            print(
                f"Stream {idx}: status={resp.status_code} | "
                f"X-RateLimit-Limit={resp.headers.get('x-ratelimit-limit')} | "
                f"X-RateLimit-Remaining={resp.headers.get('x-ratelimit-remaining')}"
            )


if __name__ == "__main__":
    asyncio.run(simulate())
