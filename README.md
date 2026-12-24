# TokenCask

[![CI](https://github.com/mostafa891/tokencask/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafa891/tokencask/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

High-performance, **cost-based Token Bucket** rate limiting for Python, FastAPI, Django, and any ASGI framework — powered by a deadlock-free **Rust** in-memory engine, atomic **Redis/Valkey/Dragonfly** Lua scripts, and single-round-trip **PostgreSQL** upserts.

Built for both classic HTTP throttling (`cost=1`) and **AI / LLM workloads** (variable token costs, reserve-then-reconcile, streaming token tracking, and bounded debt).

---

## Features

- **Rust In-Memory Engine (`MemoryBackend` / `AsyncMemoryBackend`):**
  - Monotonic `std::time::Instant` clock (immune to NTP clock jumps).
  - Bounded `quick_cache` (S3-FIFO $O(1)$ eviction) + per-bucket `parking_lot::Mutex` (deadlock-free).
  - Sub-microsecond hot paths avoid CPython GIL thrashing for **655k+ ops/s** across 4–16 threads, while bulk `clear()` releases the GIL via `py.allow_threads`.
- **Distributed Backends:**
  - **Redis / Valkey / Dragonfly:** Single atomic Lua script using `KEYS[1]` (Cluster-safe), `TIME`, zero writes on rejection, and debt-aware `PEXPIRE`.
  - **PostgreSQL (`psycopg` v3):** Single atomic `INSERT ... ON CONFLICT DO UPDATE ... WHERE` Data-Modifying CTE with **zero MVCC writes on rejection**, `clock_timestamp()`, debt-aware `expires_at`, and `cleanup_expired()`.
- **Resilience First:** Automatic `fallback` Insurance Limiter (e.g., fall back to local Rust memory if Redis drops) + configurable `fail_open=True/False`.
- **LLM & Framework Ready:**
  - `token_budget()` / `track_stream()` with automatic **OpenAI**, **Anthropic**, and **Google Gemini (`usage_metadata`)** streaming reconciliation, weighted `input_weight` / `output_weight`, and `GeneratorExit` protection.
  - FastAPI `Depends(RateLimit(...))`, Django `@rate_limit` (sync & async views), and zero-dependency Pure ASGI 3.0 `ASGIRateLimitMiddleware`.
  - Zero core runtime dependencies (`abi3-py39` wheels for Python 3.9–3.14+).

---

## Installation

```bash
# In-memory Rust engine + Pure ASGI + LLM helpers (zero Python runtime deps)
pip install tokencask

# With optional integrations
pip install "tokencask[redis]"
pip install "tokencask[postgres]"
pip install "tokencask[fastapi]"
pip install "tokencask[django]"
pip install "tokencask[all]"
```

---

## Quick Start

### 1. Pure Python & Resilience Fallback

```python
import redis
from tokencask import MemoryBackend, RateLimiter, RedisBackend

# Configure aggressive timeouts so fallback triggers immediately during Redis stalls
client = redis.Redis(
    host="localhost",
    port=6379,
    socket_timeout=0.05,
    socket_connect_timeout=0.05,
)

limiter = RateLimiter(
    backend=RedisBackend(client),
    capacity=100,
    refill_rate=10,  # 10 tokens/sec
    fallback=MemoryBackend(max_keys=100_000),  # Local Rust insurance limiter
    fail_open=True,
)

res = limiter.allow("user:42", cost=5)
if not res.allowed:
    print(f"Retry after {res.retry_after:.2f}s")
```

### 2. LLM Token Budgets & Streaming Reconciliation

> **Tip for AI APIs:** Reserve only known **`estimated=prompt_tokens`** before calling the LLM instead of `prompt_tokens + max_tokens` to avoid false rejections on users with healthy balances, and set `max_debt` on `RateLimiter` to absorb small completion overages safely.

```python
from tokencask import MemoryBackend, RateLimiter
from tokencask.adapters import token_budget, track_stream

limiter = RateLimiter(MemoryBackend(), capacity=10_000, refill_rate=200, max_debt=1_000)

# Option A: Context manager for non-streaming calls
with token_budget(limiter, "org:acme", estimated=350) as budget:
    response = call_llm()
    budget.record_actual(response.usage.total_tokens)  # auto-reconciles on exit

# Option B: Transparent streaming wrapper (OpenAI / Anthropic / dict chunks)
for chunk in track_stream(limiter, "org:acme", stream_llm(), estimated=350):
    send_to_client(chunk)
```

### 3. FastAPI & Pure ASGI Middleware (Streaming-Safe)

```python
from typing import Annotated
from fastapi import Depends, FastAPI
from tokencask import AsyncMemoryBackend, AsyncRateLimiter, RateLimitResult
from tokencask.adapters import ASGIRateLimitMiddleware
from tokencask.adapters.fastapi import RateLimit

app = FastAPI()
limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=60, refill_rate=1)

# Option A: Route-level dependency
@app.get("/search")
async def search(limit: Annotated[RateLimitResult, Depends(RateLimit(limiter, cost=2))]):
    return {"remaining": limit.remaining}

# Option B: Pure ASGI Middleware (works on StreamingResponse, FastAPI, Starlette, Litestar, Quart)
asgi_app = ASGIRateLimitMiddleware(app, limiter, cost=1)
```

### 4. Django (Sync & Async Views)

```python
from django.http import HttpRequest, HttpResponse
from tokencask import AsyncMemoryBackend, AsyncRateLimiter, MemoryBackend, RateLimiter
from tokencask.adapters.django import rate_limit

sync_limiter = RateLimiter(MemoryBackend(), capacity=30, refill_rate=1)
async_limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=30, refill_rate=1)

@rate_limit(sync_limiter, cost=1)
def my_view(request: HttpRequest) -> HttpResponse:
    return HttpResponse("ok")

@rate_limit(async_limiter, cost=2)
async def my_async_view(request: HttpRequest) -> HttpResponse:
    return HttpResponse("ok")
```

### 5. PostgreSQL (No Redis Required)

```python
from psycopg_pool import ConnectionPool
from tokencask import PostgresBackend, RateLimiter

pool = ConnectionPool("postgresql://postgres:postgres@localhost:5432/postgres")
backend = PostgresBackend(pool)
backend.init_schema()  # Creates `rate_limits` table + expires_at index

limiter = RateLimiter(backend, capacity=100, refill_rate=5)
# Run periodically via cron/worker:
# backend.cleanup_expired()
```

---

## Production Notes

- **Multi-Worker Deployments (`uvicorn --workers 4` / Gunicorn):** `MemoryBackend` is per-process. Running 4 worker processes multiplies effective limits by 4x. Use `RedisBackend` or `PostgresBackend` for multi-process or multi-node consistency.
- **Redis Timeouts:** Always configure short `socket_timeout=0.05` and `socket_connect_timeout=0.05` on your Redis client so `fallback` / `fail_open` triggers promptly instead of stalling request workers.
- **FastAPI Custom Responses:** Returning a manual `JSONResponse` or `StreamingResponse` from a route bypasses FastAPI's injected `Response.headers` in `Depends(RateLimit(...))`. Use `ASGIRateLimitMiddleware` whenever routes return custom response objects or streams.
- **Reverse Proxies:** Default IP key extractors intentionally read the direct peer IP (`request.client.host`, `REMOTE_ADDR`, `scope["client"]`) and **never** trust `X-Forwarded-For` by default to prevent IP spoofing. Supply a custom `key_func` if running behind a trusted proxy.

---

## Benchmarks (`tokencask` vs `limits` vs `pyrate-limiter`)

**Environment & Methodology:**
- **Hardware:** AMD Ryzen 7 7435HS (16 logical cores), Linux, Python 3.12.3, Rust `--release` build.
- **Methodology:** Cost-based Token Bucket (`tokencask`) vs `FixedWindowRateLimiter` (`limits`) vs `InMemoryBucket` (`pyrate-limiter`). Memory measured as RSS delta inside isolated subprocesses.

```bash
maturin develop --release
uv pip install limits pyrate-limiter
uv run python benchmarks/bench_memory.py --million
```

| Metric | `tokencask` (Rust) | `limits` (Python) | `pyrate-limiter` (Python) |
| :--- | ---: | ---: | ---: |
| **Memory (100k keys RSS delta)** | **15.7 MiB** *(bounded)* | 40.4 MiB *(unbounded)* | *N/A (single shared bucket)* |
| **Memory (1M keys RSS delta)** | **154.9 MiB** *(bounded)* | 317.1 MiB *(unbounded)* | *N/A (single shared bucket)* |
| **1-Thread Throughput** | **598,519 ops/s** | 408,128 ops/s | 254,402 ops/s |
| **16-Thread Throughput** | **578,156 ops/s** | 407,222 ops/s | 326,642 ops/s |
| **Latency p50 / p95 / p99 (churn)** | **1.81 / 2.78 / 3.99 µs** | 3.33 / 6.50 / 11.32 µs | 4.82 / 5.30 / 8.42 µs |

> **Note on `pyrate-limiter` RSS:** A standalone `InMemoryBucket` shares one bucket (`8.0 MiB` constant regardless of key count); per-key isolation requires a custom `BucketFactory`.

**Distributed Redis Atomic Lua (`127.0.0.1:6379`):**
- **Latency (2k calls):** `p50: 150.5 µs` | `p95: 281.9 µs` | `p99: 378.5 µs`
- **Throughput:** `4,771 ops/s` (1 thread) | `5,781 ops/s` (8 threads)

---

## Roadmap (`v0.2.0`)

- Atomic **Multi-Limit** enforcement (RPM + TPM in a single Lua script using Redis Cluster Hash Tags `{key}`).
- **Ephemeral Local Rejection Cache** to skip Redis round-trips while a key is known-blocked.
- Client-side blocking **`wait()` / `acquire()`** for outbound API throttling.

---

## License

MIT — see [LICENSE](LICENSE).
