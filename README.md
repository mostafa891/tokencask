# TokenCask

[![CI](https://github.com/mostafa891/tokencask/actions/workflows/ci.yml/badge.svg)](https://github.com/mostafa891/tokencask/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tokencask.svg)](https://pypi.org/project/tokencask/)
[![Python](https://img.shields.io/badge/Python-3.9%E2%80%933.14-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Cost-based Token Bucket rate limiting for Python and AI/LLM APIs.** Powered by a bounded, deadlock-free **Rust** in-memory engine, atomic **Redis/Valkey/Dragonfly** Lua scripts, and zero-write-on-reject **PostgreSQL** upserts — with **zero core runtime dependencies**.

[Install](#installation) · [Why TokenCask](#why-tokencask) · [Quick Start](#quick-start) · [Frameworks & Backends](#frameworks--backends) · [Benchmarks](#benchmarks) · [Architecture](#architecture--engineering-guarantees) · [Production Notes](#production-notes)

```python
from tokencask import LimitRule, MemoryBackend, MultiRateLimiter

limiter = MultiRateLimiter(
    MemoryBackend(),
    [
        LimitRule(name="rpm", capacity=60, refill_rate=1),
        LimitRule(name="tpm", capacity=100_000, refill_rate=1_666.7, max_debt=5_000),
    ],
)

res = limiter.allow("org:acme", {"rpm": 1, "tpm": 2_000})
# Enforces RPM and TPM atomically — all-or-nothing, zero partial deductions.
```

---

## Installation

```bash
# Rust in-memory engine + Pure ASGI middleware + LLM helpers (zero Python runtime deps)
pip install tokencask

# Optional integrations
pip install "tokencask[redis]"
pip install "tokencask[postgres]"
pip install "tokencask[fastapi]"
pip install "tokencask[django]"
pip install "tokencask[all]"
```

Pre-built `abi3-py39` wheels are published for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `arm64`), and Windows (`x64`) — no Rust toolchain required.

---

## Why TokenCask?

Traditional HTTP rate limiters assume every request costs `1`. AI/LLM workloads need variable token costs, post-response reconciliation, bounded debt, and atomic `RPM + TPM` enforcement without unbounded memory growth.

| Capability | `tokencask` | `limits` | `pyrate-limiter` |
| :--- | :---: | :---: | :---: |
| Bounded memory (`100k` keys RSS delta) | **15.7 MiB** (S3-FIFO) | 40.4 MiB (unbounded) | *Shared bucket only* |
| Variable token cost + `refund()` / `reconcile` | Yes | No | Partial |
| Atomic Multi-Limit (`RPM + TPM` in 1 round trip) | Yes | No | Multi-check |
| Streaming LLM helpers (OpenAI / Anthropic / Gemini) | Yes | No | No |
| Local flood rejection cache (`58.2x` Redis speedup) | Yes | No | No |
| Redis Cluster Lua + zero-write PostgreSQL backend | Yes | Redis only | Redis / SQLite |
| FastAPI / Pure ASGI (streaming-safe) / Django adapters | Yes | External | External |
| Zero core Python runtime dependencies | Yes (`abi3-py39`) | No | No |

---

## Quick Start

### 1. LLM Token Budgets & Streaming Reconciliation

> **Tip:** Reserve only the known **`estimated=prompt_tokens`** before calling the model instead of `prompt_tokens + max_tokens` to avoid rejecting users with healthy balances. Configure `max_debt` on `RateLimiter` to absorb completion overages safely.

```python
from tokencask import MemoryBackend, RateLimiter
from tokencask.adapters import token_budget, track_stream

limiter = RateLimiter(MemoryBackend(), capacity=10_000, refill_rate=200, max_debt=1_000)

# Non-streaming: auto-reconciles actual usage on exit (or refunds on error)
with token_budget(limiter, "org:acme", estimated=350) as budget:
    response = call_llm()
    budget.record_actual(response.usage.total_tokens)

# Streaming: transparent wrapper for OpenAI, Anthropic, Gemini (usage_metadata), or dict chunks
for chunk in track_stream(limiter, "org:acme", stream_llm(), estimated=350):
    send_to_client(chunk)
```

Also supports weighted `input_weight` / `output_weight` billing and `GeneratorExit` cleanup on aborted streams.

### 2. Atomic Multi-Limit (`RPM + TPM`)

Enforce multiple rules together as a single all-or-nothing transaction across `MemoryBackend`, `RedisBackend` (Cluster Hash Tags `{key}`), or `PostgresBackend`:

```python
from tokencask import LimitRule, MemoryBackend, MultiRateLimiter

rules = [
    LimitRule(name="rpm", capacity=60, refill_rate=1, default_cost=1),
    LimitRule(name="tpm", capacity=100_000, refill_rate=1_666.7, default_cost=500, max_debt=5_000),
]

limiter = MultiRateLimiter(MemoryBackend(), rules)
res = limiter.allow("org:acme", {"rpm": 1, "tpm": 2_000})

if not res.allowed:
    print(f"Blocked by {res.blocking_rule}; retry after {res.retry_after:.2f}s")
```

### 3. Redis Resilience Fallback & Local Flood Cache

Pair a distributed backend with a local Rust insurance limiter (`fallback`) and an optional bounded negative cache (`rejection_cache=True`) to short-circuit floods on already-exhausted keys:

```python
import redis
from tokencask import MemoryBackend, RateLimiter, RedisBackend

# Short timeouts ensure fallback activates promptly during Redis stalls
client = redis.Redis(
    host="localhost",
    port=6379,
    socket_timeout=0.05,
    socket_connect_timeout=0.05,
)

limiter = RateLimiter(
    backend=RedisBackend(client),
    capacity=100,
    refill_rate=10,
    fallback=MemoryBackend(max_keys=100_000),
    fail_open=True,
    rejection_cache=True,
    rejection_cache_max_keys=10_000,
    rejection_cache_max_ttl=5.0,
)

res = limiter.allow("user:42", cost=5)
if not res.allowed:
    print(f"Retry after {res.retry_after:.2f}s")
```

Lower-cost requests, `cost=0.0` peeks, and `refund()` calls automatically bypass or invalidate the cache.

### 4. Client-Side Outbound Throttling (`acquire()`)

Smooth outbound API calls with monotonic deadlines, fail-fast `RateLimitTimeoutError`, and budget-clamped jitter (sync & async):

```python
from tokencask import MemoryBackend, RateLimiter, RateLimitTimeoutError

outbound = RateLimiter(MemoryBackend(), capacity=5, refill_rate=2)

try:
    outbound.acquire("openai:api", cost=1, timeout=2.0, jitter=0.05)
    call_external_api()
except RateLimitTimeoutError as exc:
    retry = exc.result.retry_after if exc.result else 0.0
    print(f"Timed out; retry after {retry:.2f}s")
```

---

## Frameworks & Backends

### FastAPI & Pure ASGI (Streaming-Safe)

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

# Option B: Pure ASGI middleware (safe for StreamingResponse, FastAPI, Starlette, Litestar, Quart)
asgi_app = ASGIRateLimitMiddleware(app, limiter, cost=1)
```

### Django (Sync & Async Views)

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

### PostgreSQL (`psycopg` v3 — No Redis Required)

```python
from psycopg_pool import ConnectionPool
from tokencask import PostgresBackend, RateLimiter

pool = ConnectionPool("postgresql://postgres:postgres@localhost:5432/postgres")
backend = PostgresBackend(pool)
backend.init_schema()  # Creates `rate_limits` table + `expires_at` index

limiter = RateLimiter(backend, capacity=100, refill_rate=5)

# Run periodically from cron or a background worker:
# backend.cleanup_expired()
```

---

## Benchmarks

**Environment:** AMD Ryzen 7 7435HS (16 logical cores), Linux, Python 3.12.3, Rust `--release` build. Memory measured as RSS delta in isolated subprocesses.

```bash
maturin develop --release
uv pip install limits pyrate-limiter
uv run python benchmarks/bench_memory.py --million
```

### Single-Node In-Memory (`tokencask` vs `limits` vs `pyrate-limiter`)

| Metric | `tokencask` (Rust) | `limits` (Python) | `pyrate-limiter` (Python) |
| :--- | ---: | ---: | ---: |
| **Memory (`100k` keys RSS delta)** | **15.7 MiB** *(bounded)* | 40.4 MiB *(unbounded)* | *N/A (shared bucket)* |
| **Memory (`1M` keys RSS delta)** | **154.9 MiB** *(bounded)* | 317.1 MiB *(unbounded)* | *N/A (shared bucket)* |
| **1-Thread Throughput** | **598,519 ops/s** | 408,128 ops/s | 254,402 ops/s |
| **16-Thread Throughput** | **578,156 ops/s** | 407,222 ops/s | 326,642 ops/s |
| **Latency p50 / p95 / p99 (churn)** | **1.81 / 2.78 / 3.99 µs** | 3.33 / 6.50 / 11.32 µs | 4.82 / 5.30 / 8.42 µs |

> *Note:* A standalone `pyrate-limiter` `InMemoryBucket` shares one bucket (`8.0 MiB` constant); per-key isolation requires a custom `BucketFactory`.

### Distributed Redis & `v0.2.0` Features

| Workload | Throughput | Latency (p50 / p95 / p99) |
| :--- | ---: | ---: |
| **Redis Atomic Lua** (`127.0.0.1:6379`) | 4,771 ops/s (1T) · 5,781 ops/s (8T) | 150.5 / 281.9 / 378.5 µs |
| **Rust Atomic Multi-Limit** (RPM + TPM, 2 rules) | 226,765 ops/s (1T) · 201,513 ops/s (8T) | 4.36 / 5.72 / 8.72 µs |
| **Redis Flood (2k rejects, cache OFF)** | 8,796 ops/s | 100.83 / 161.20 / 259.46 µs |
| **Redis Flood (2k rejects, `rejection_cache=True`)** | **511,679 ops/s (58.2x faster)** | **1.40 / 2.79 / 2.89 µs** |

*On localhost, `rejection_cache=True` yields a 58.2x speedup; over real network RTT the margin widens by orders of magnitude.*

---

## Architecture & Engineering Guarantees

- **Rust In-Memory Engine:** Uses monotonic `std::time::Instant` (immune to NTP jumps), bounded `quick_cache` with S3-FIFO O(1) eviction, and per-bucket `parking_lot::Mutex` locks. Multi-rule calls acquire locks in canonical sorted order to prevent deadlocks and leave buckets untouched on rejection. Bulk `clear()` releases the GIL via `py.allow_threads`.
- **Redis / Valkey / Dragonfly:** Single atomic Lua script using Redis `TIME`, zero writes on rejection, and debt-aware `PEXPIRE`. Multi-limit scripts enforce all rules in a single two-pass Lua call using Cluster Hash Tags (`{key}`).
- **PostgreSQL (`psycopg` v3):** Single atomic `INSERT ... ON CONFLICT DO UPDATE ... WHERE` Data-Modifying CTE using `clock_timestamp()` with **zero MVCC tuple writes on rejection** and debt-aware `expires_at`. Multi-limit operations serialize via ordered `pg_advisory_xact_lock` + `FOR UPDATE`.
- **ABA-Safe Local Rejection Cache:** Bounded Rust negative cache (`RustRejectionCache`) with cost-aware bypass, Dekker `AtomicU64` invalidation epochs (preventing stale writes from in-flight `allow()` racing with `refund()`), conservative RTT subtraction, and zero poisoning from `fallback` rejections.

---

## Production Notes

- **Multi-Worker Deployments (`uvicorn --workers 4` / Gunicorn):** `MemoryBackend` is per-process, so 4 workers multiply effective limits by 4x. Use `RedisBackend` or `PostgresBackend` for shared consistency.
- **Redis Timeouts:** Always set tight `socket_timeout=0.05` and `socket_connect_timeout=0.05` so `fallback` / `fail_open` triggers promptly instead of stalling workers.
- **FastAPI Custom Responses:** Returning a manual `JSONResponse` or `StreamingResponse` bypasses injected `Response.headers` in `Depends(RateLimit(...))`. Use `ASGIRateLimitMiddleware` for custom or streaming responses.
- **Reverse Proxies:** Default key extractors read the direct peer IP (`request.client.host`, `REMOTE_ADDR`, `scope["client"]`) and never trust `X-Forwarded-For` by default to prevent IP spoofing. Supply a custom `key_func` behind a trusted proxy.

---

## License

MIT — see [LICENSE](LICENSE).
