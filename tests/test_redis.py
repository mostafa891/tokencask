"""Integration & concurrency tests for Redis / Valkey backends."""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections.abc import AsyncGenerator, Generator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import pytest_asyncio
import redis
import redis.asyncio as aioredis
from redis.exceptions import ConnectionError as RedisConnectionError

from tokencask import (
    AsyncBackend,
    AsyncMemoryBackend,
    AsyncRateLimiter,
    AsyncRedisBackend,
    CostExceedsCapacityError,
    MemoryBackend,
    RateLimiter,
    RateLimitResult,
    RedisBackend,
    SyncBackend,
)


@pytest.fixture
def key_prefix() -> str:
    return f"tg_test:{uuid.uuid4().hex[:10]}:"


@pytest.fixture
def redis_client(key_prefix: str) -> Generator[redis.Redis, None, None]:
    client = redis.Redis(host="127.0.0.1", port=6379, db=15, socket_timeout=2.0)
    client.ping()
    try:
        yield client
    finally:
        keys = list(client.scan_iter(match=f"{key_prefix}*"))
        if keys:
            client.delete(*keys)
        client.close()


@pytest_asyncio.fixture
async def async_redis_client(key_prefix: str) -> AsyncGenerator[aioredis.Redis, None]:
    client = aioredis.Redis(host="127.0.0.1", port=6379, db=15, socket_timeout=2.0)
    await client.ping()
    try:
        yield client
    finally:
        keys = [k async for k in client.scan_iter(match=f"{key_prefix}*")]
        if keys:
            await client.delete(*keys)
        await client.aclose()


def test_redis_protocols_and_validation(redis_client: redis.Redis) -> None:
    backend = RedisBackend(redis_client)
    assert isinstance(backend, SyncBackend)

    with pytest.raises(TypeError, match="register_script"):
        RedisBackend("not-a-client")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="register_script"):
        AsyncRedisBackend("not-a-client")  # type: ignore[arg-type]

    # Direct backend validation (without RateLimiter wrapper).
    with pytest.raises(ValueError, match="empty"):
        backend.allow("", 10.0, 1.0, 1.0)
    with pytest.raises(TypeError, match="str"):
        backend.allow(123, 10.0, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(CostExceedsCapacityError):
        backend.allow("k", 10.0, 1.0, 11.0)
    with pytest.raises(ValueError, match="finite"):
        backend.consume("k", 10.0, 1.0, float("nan"))

    limiter = RateLimiter(backend, capacity=10.0, refill_rate=1.0)
    with pytest.raises(CostExceedsCapacityError):
        limiter.allow("too-expensive", cost=11.0)


def test_redis_allow_no_write_on_reject_peek_and_pexpire(
    redis_client: redis.Redis,
    key_prefix: str,
) -> None:
    backend = RedisBackend(redis_client)
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=2.0, key_prefix=key_prefix)

    # Dry-run peek on unseen key must NOT create a Redis key.
    peek = limiter.allow("u1", cost=0.0)
    assert peek.allowed is True
    assert peek.remaining == 10.0
    assert redis_client.exists(f"{key_prefix}u1") == 0

    # Consume 6 tokens -> key created with PEXPIRE (~10_000 ms for 10 / 2 * 2000).
    res = limiter.allow("u1", cost=6.0)
    assert res.allowed is True
    assert res.remaining == pytest.approx(4.0, abs=1e-2)
    pttl = redis_client.pttl(f"{key_prefix}u1")
    assert 8_000 <= pttl <= 10_000

    # Reject must NOT overwrite tokens, last_refill, or extend TTL.
    time.sleep(0.05)
    hash_before_reject = redis_client.hgetall(f"{key_prefix}u1")
    ttl_before_reject = redis_client.pttl(f"{key_prefix}u1")
    rejected = limiter.allow("u1", cost=8.0)
    assert rejected.allowed is False
    assert rejected.retry_after > 0.0
    assert redis_client.hgetall(f"{key_prefix}u1") == hash_before_reject
    ttl_after_reject = redis_client.pttl(f"{key_prefix}u1")
    assert ttl_after_reject <= ttl_before_reject


def test_redis_refill_accuracy_and_decode_responses(key_prefix: str) -> None:
    decoded_client = redis.Redis(
        host="127.0.0.1",
        port=6379,
        db=15,
        decode_responses=True,
        socket_timeout=2.0,
    )
    try:
        limiter = RateLimiter(
            RedisBackend(decoded_client),
            capacity=10.0,
            refill_rate=20.0,
            key_prefix=key_prefix,
        )
        limiter.allow("refill", cost=10.0)
        t_after_drain = time.monotonic()

        time.sleep(0.12)

        t_before_peek = time.monotonic()
        peek = limiter.allow("refill", cost=0.0)
        t_after_peek = time.monotonic()

        min_exp = min(10.0, max(0.0, t_before_peek - t_after_drain) * 20.0)
        max_exp = min(10.0, max(0.0, t_after_peek - t_after_drain) * 20.0)
        assert min_exp - 0.2 <= peek.remaining <= max_exp + 0.2
    finally:
        keys = list(decoded_client.scan_iter(match=f"{key_prefix}*"))
        if keys:
            decoded_client.delete(*keys)
        decoded_client.close()


def test_redis_llm_consume_max_debt_refund_and_reconcile(
    redis_client: redis.Redis,
    key_prefix: str,
) -> None:
    limiter = RateLimiter(
        RedisBackend(redis_client),
        capacity=100.0,
        refill_rate=1e-6,
        max_debt=25.0,
        key_prefix=key_prefix,
    )

    # Unseen refund must be a no-op without writing a key.
    unseen = limiter.refund("unseen-refund", amount=20.0)
    assert unseen.remaining == 100.0
    assert redis_client.exists(f"{key_prefix}unseen-refund") == 0

    limiter.allow("llm", cost=60.0)
    down = limiter.reconcile("llm", estimated=60.0, actual=20.0)
    assert down.remaining == pytest.approx(80.0, abs=1e-2)

    eq = limiter.reconcile("llm", estimated=20.0, actual=20.0)
    assert eq.remaining == pytest.approx(80.0, abs=1e-2)

    up = limiter.reconcile("llm", estimated=10.0, actual=150.0)
    assert up.remaining == pytest.approx(-25.0, abs=1e-2)

    # allow() while in debt computes retry_after covering debt + requested cost.
    blocked = limiter.allow("llm", cost=5.0)
    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(30.0 / 1e-6, rel=1e-2)

    # refund() caps cleanly at capacity.
    capped = limiter.refund("llm", amount=500.0)
    assert capped.remaining == 100.0

    # Deep debt (max_debt > capacity) must extend PEXPIRE to cover full debt repayment.
    debt_limiter = RateLimiter(
        RedisBackend(redis_client),
        capacity=10.0,
        refill_rate=1.0,
        max_debt=100.0,
        key_prefix=key_prefix,
    )
    debt_limiter.consume("deep-debt-ttl", cost=90.0)  # remaining = -80 -> deficit = 90 -> TTL = 180s
    assert redis_client.pttl(f"{key_prefix}deep-debt-ttl") > 150_000

    # max_debt=0.0 normalizes -0.0 cleanly.
    zero_debt = RateLimiter(
        RedisBackend(redis_client),
        capacity=10.0,
        refill_rate=1e-6,
        max_debt=0.0,
        key_prefix=key_prefix,
    )
    res = zero_debt.consume("zero-debt", cost=25.0)
    assert res.remaining == 0.0
    assert math.copysign(1.0, res.remaining) > 0.0


def test_redis_50_threads_concurrency_atomicity(
    redis_client: redis.Redis,
    key_prefix: str,
) -> None:
    """50 threads hit the same Redis key simultaneously; Lua must allow exactly 25."""
    limiter = RateLimiter(
        RedisBackend(redis_client),
        capacity=25.0,
        refill_rate=1e-6,
        key_prefix=key_prefix,
    )
    num_threads = 50
    barrier = Barrier(num_threads, timeout=10.0)

    def worker() -> RateLimitResult:
        barrier.wait()
        return limiter.allow("hot-redis-key", cost=1.0)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        results = [f.result() for f in [pool.submit(worker) for _ in range(num_threads)]]

    assert sum(1 for r in results if r.allowed) == 25
    assert sum(1 for r in results if not r.allowed) == 25


def test_redis_resilience_fallback_and_fail_open_on_real_disconnect(key_prefix: str) -> None:
    dead_client = redis.Redis(
        host="127.0.0.1",
        port=6399,
        socket_connect_timeout=0.05,
        socket_timeout=0.05,
    )
    try:
        # 1. Fallback to Rust MemoryBackend when Redis is unreachable.
        fb_limiter = RateLimiter(
            RedisBackend(dead_client),
            capacity=10.0,
            refill_rate=1e-6,
            fallback=MemoryBackend(),
            key_prefix=key_prefix,
        )
        fb_res = fb_limiter.allow("fb", cost=4.0)
        assert fb_res.allowed is True
        assert fb_res.remaining == pytest.approx(6.0, abs=1e-3)

        # 2. fail_open=True without fallback returns full capacity allowed.
        open_limiter = RateLimiter(
            RedisBackend(dead_client),
            capacity=10.0,
            refill_rate=1.0,
            fail_open=True,
            key_prefix=key_prefix,
        )
        open_res = open_limiter.allow("open", cost=3.0)
        assert open_res.allowed is True
        assert open_res.remaining == 10.0

        # 3. fail_open=False propagates the Redis ConnectionError.
        closed_limiter = RateLimiter(
            RedisBackend(dead_client),
            capacity=10.0,
            refill_rate=1.0,
            fail_open=False,
            key_prefix=key_prefix,
        )
        with pytest.raises(RedisConnectionError):
            closed_limiter.allow("closed", cost=1.0)
    finally:
        dead_client.close()


@pytest.mark.asyncio
async def test_async_redis_concurrency_and_fallback(
    async_redis_client: aioredis.Redis,
    key_prefix: str,
) -> None:
    backend = AsyncRedisBackend(async_redis_client)
    assert isinstance(backend, AsyncBackend)

    limiter = AsyncRateLimiter(
        backend,
        capacity=15.0,
        refill_rate=1e-6,
        max_debt=10.0,
        key_prefix=key_prefix,
    )

    results = await asyncio.gather(*[limiter.allow("async-hot", cost=1.0) for _ in range(25)])
    assert sum(1 for r in results if r.allowed) == 15
    assert sum(1 for r in results if not r.allowed) == 10

    await limiter.allow("async-llm", cost=10.0)
    reconciled = await limiter.reconcile("async-llm", estimated=10.0, actual=4.0)
    assert reconciled.remaining == pytest.approx(11.0, abs=1e-2)

    dead_async = aioredis.Redis(
        host="127.0.0.1",
        port=6399,
        socket_connect_timeout=0.05,
        socket_timeout=0.05,
    )
    try:
        fb_async = AsyncRateLimiter(
            AsyncRedisBackend(dead_async),
            capacity=10.0,
            refill_rate=1e-6,
            fallback=AsyncMemoryBackend(),
            key_prefix=key_prefix,
        )
        res = await fb_async.allow("async-fb", cost=3.0)
        assert res.allowed is True
        assert res.remaining == pytest.approx(7.0, abs=1e-3)

        open_async = AsyncRateLimiter(
            AsyncRedisBackend(dead_async),
            capacity=10.0,
            refill_rate=1.0,
            fail_open=True,
            key_prefix=key_prefix,
        )
        assert (await open_async.allow("async-open", cost=2.0)).allowed is True

        closed_async = AsyncRateLimiter(
            AsyncRedisBackend(dead_async),
            capacity=10.0,
            refill_rate=1.0,
            fail_open=False,
            key_prefix=key_prefix,
        )
        with pytest.raises(RedisConnectionError):
            await closed_async.allow("async-closed", cost=1.0)
    finally:
        await dead_async.aclose()
