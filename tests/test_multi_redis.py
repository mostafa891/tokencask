"""Integration & concurrency tests for Redis atomic multi-limit Lua operations."""

from __future__ import annotations

import asyncio
import math
import uuid
from collections.abc import AsyncGenerator, Generator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import pytest_asyncio
import redis
import redis.asyncio as aioredis

from tokencask import (
    AsyncMultiBackend,
    AsyncRedisBackend,
    CostExceedsCapacityError,
    RedisBackend,
    SyncMultiBackend,
)


@pytest.fixture
def key_prefix() -> str:
    return f"tg_mtest:{uuid.uuid4().hex[:10]}:"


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
async def async_redis_client(
    key_prefix: str,
) -> AsyncGenerator[aioredis.Redis, None]:
    client = aioredis.Redis(host="127.0.0.1", port=6379, db=15, socket_timeout=2.0)
    await client.ping()
    try:
        yield client
    finally:
        keys = [k async for k in client.scan_iter(match=f"{key_prefix}*")]
        if keys:
            await client.delete(*keys)
        await client.aclose()


def test_redis_multi_protocols_and_validation(
    redis_client: redis.Redis, key_prefix: str
) -> None:
    backend = RedisBackend(redis_client)
    assert isinstance(backend, SyncMultiBackend)
    assert backend.allow_many([]) == []
    assert backend.consume_many([]) == []
    assert backend.refund_many([]) == []

    rpm_key = f"{key_prefix}{{u1}}:rpm"
    tpm_key = f"{key_prefix}{{u1}}:tpm"

    with pytest.raises(ValueError, match="duplicate key"):
        backend.allow_many([(rpm_key, 10.0, 1.0, 1.0), (rpm_key, 10.0, 1.0, 1.0)])
    assert redis_client.exists(rpm_key) == 0

    with pytest.raises(CostExceedsCapacityError):
        backend.allow_many([(rpm_key, 10.0, 1e-6, 1.0), (tpm_key, 5.0, 1e-6, 6.0)])
    assert redis_client.exists(rpm_key) == 0
    assert redis_client.exists(tpm_key) == 0

    with pytest.raises(ValueError):
        backend.allow_many([("", 10.0, 1.0, 1.0)])
    with pytest.raises(ValueError):
        backend.allow_many([(rpm_key, 10.0, math.nan, 1.0)])
    with pytest.raises(ValueError):
        backend.consume_many([(rpm_key, 10.0, 1.0, 1.0, -5.0)])
    with pytest.raises(ValueError):
        backend.refund_many([(rpm_key, 10.0, 1.0, -1.0)])


def test_redis_allow_many_all_or_nothing_zero_write_on_reject_and_hash_tags(
    redis_client: redis.Redis, key_prefix: str
) -> None:
    backend = RedisBackend(redis_client)
    rpm_key = f"{key_prefix}{{user:1}}:rpm"
    tpm_key = f"{key_prefix}{{user:1}}:tpm"

    # Seed TPM to 50 remaining; RPM is peeked (must NOT create a key in Redis).
    init = backend.allow_many(
        [
            (rpm_key, 10.0, 1e-6, 0.0),
            (tpm_key, 100.0, 1e-6, 50.0),
        ]
    )
    assert init[0].allowed is True
    assert init[1].allowed is True
    assert redis_client.exists(rpm_key) == 0
    assert redis_client.exists(tpm_key) == 1

    # RPM would pass (1 <= 10) while TPM fails (80 > 50).
    # Zero writes allowed: RPM key MUST STILL NOT EXIST and TPM remains 50.
    denied = backend.allow_many(
        [
            (rpm_key, 10.0, 1e-6, 1.0),
            (tpm_key, 100.0, 1e-6, 80.0),
        ]
    )
    assert denied[0].allowed is True
    assert denied[0].remaining == pytest.approx(10.0, abs=1e-3)
    assert denied[1].allowed is False
    assert denied[1].remaining == pytest.approx(50.0, abs=1e-3)
    assert denied[1].retry_after > 0.0
    assert redis_client.exists(rpm_key) == 0

    # Fitting request writes both keys atomically with positive PEXPIRE.
    ok = backend.allow_many(
        [
            (rpm_key, 10.0, 1e-6, 1.0),
            (tpm_key, 100.0, 1e-6, 40.0),
        ]
    )
    assert ok[0].allowed is True
    assert ok[0].remaining == pytest.approx(9.0, abs=1e-3)
    assert ok[1].allowed is True
    assert ok[1].remaining == pytest.approx(10.0, abs=1e-3)
    assert redis_client.pttl(rpm_key) > 0
    assert redis_client.pttl(tpm_key) > 0


def test_redis_consume_many_refund_many_and_decode_responses(key_prefix: str) -> None:
    client = redis.Redis(
        host="127.0.0.1",
        port=6379,
        db=15,
        socket_timeout=2.0,
        decode_responses=True,
    )
    client.ping()
    try:
        backend = RedisBackend(client)
        rpm_key = f"{key_prefix}{{dec}}:rpm"
        tpm_key = f"{key_prefix}{{dec}}:tpm"
        peek_key = f"{key_prefix}{{dec}}:peek"
        ghost_key = f"{key_prefix}{{dec}}:ghost"

        consumed = backend.consume_many(
            [
                (rpm_key, 10.0, 1.0, 10.0, 0.0),  # max_debt=0 -> normalizes -0.0
                (tpm_key, 100.0, 1.0, 150.0, 30.0),  # clamped at -30.0
                (peek_key, 50.0, 1.0, 0.0, None),  # no write
            ]
        )
        assert consumed[0].remaining == 0.0
        assert not math.copysign(1.0, consumed[0].remaining) < 0.0
        assert consumed[1].remaining == pytest.approx(-30.0, abs=1e-2)
        assert client.exists(peek_key) == 0
        # Debt-aware PEXPIRE covers deficit (capacity 100 + debt 30) * 2000ms.
        assert client.pttl(tpm_key) > 200_000

        # Pure peek (cost=0.0) on indebted bucket stays allowed=True with retry_after=0.
        debt_peek = backend.allow_many([(tpm_key, 100.0, 1.0, 0.0)])
        assert debt_peek[0].allowed is True
        assert debt_peek[0].remaining < 0.0
        assert debt_peek[0].retry_after == 0.0

        refunded = backend.refund_many(
            [
                (rpm_key, 10.0, 1.0, 50.0),
                (tpm_key, 100.0, 1.0, 40.0),
                (ghost_key, 10.0, 1.0, 5.0),
            ]
        )
        assert refunded[0].remaining == pytest.approx(10.0, abs=1e-2)
        assert refunded[1].remaining == pytest.approx(10.0, abs=1.0)
        assert refunded[2].remaining == 10.0
        assert client.exists(ghost_key) == 0
    finally:
        keys = list(client.scan_iter(match=f"{key_prefix}*"))
        if keys:
            client.delete(*keys)
        client.close()


def test_redis_50_threads_multi_atomicity_opposite_order(
    redis_client: redis.Redis, key_prefix: str
) -> None:
    backend = RedisBackend(redis_client)
    rpm_key = f"{key_prefix}{{hot}}:rpm"
    tpm_key = f"{key_prefix}{{hot}}:tpm"
    workers = 50
    barrier = Barrier(workers)

    def worker(idx: int) -> bool:
        barrier.wait()
        if idx % 2 == 0:
            items = [
                (rpm_key, 20.0, 1e-6, 1.0),
                (tpm_key, 1500.0, 1e-6, 100.0),
            ]
        else:
            items = [
                (tpm_key, 1500.0, 1e-6, 100.0),
                (rpm_key, 20.0, 1e-6, 1.0),
            ]
        return all(r.allowed for r in backend.allow_many(items))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(worker, range(workers)))

    assert sum(outcomes) == 15
    remaining = backend.allow_many(
        [
            (rpm_key, 20.0, 1e-6, 0.0),
            (tpm_key, 1500.0, 1e-6, 0.0),
        ]
    )
    assert remaining[0].remaining == pytest.approx(5.0, abs=1e-3)
    assert remaining[1].remaining == pytest.approx(0.0, abs=1e-3)


@pytest.mark.asyncio
async def test_async_redis_multi_concurrency_consume_and_refund(
    async_redis_client: aioredis.Redis, key_prefix: str
) -> None:
    backend = AsyncRedisBackend(async_redis_client)
    assert isinstance(backend, AsyncMultiBackend)
    rpm_key = f"{key_prefix}{{async}}:rpm"
    tpm_key = f"{key_prefix}{{async}}:tpm"

    results = await asyncio.gather(
        *[
            backend.allow_many(
                [
                    (rpm_key, 10.0, 1e-6, 1.0),
                    (tpm_key, 500.0, 1e-6, 100.0),
                ]
            )
            for _ in range(12)
        ]
    )
    assert sum(1 for res in results if all(r.allowed for r in res)) == 5

    peek = await backend.allow_many(
        [
            (rpm_key, 10.0, 1e-6, 0.0),
            (tpm_key, 500.0, 1e-6, 0.0),
        ]
    )
    assert peek[0].remaining == pytest.approx(5.0, abs=1e-3)
    assert peek[1].remaining == pytest.approx(0.0, abs=1e-3)

    await backend.consume_many([(rpm_key, 10.0, 1e-6, 10.0, 2.0)])
    refunded = await backend.refund_many([(rpm_key, 10.0, 1e-6, 5.0)])
    assert refunded[0].remaining == pytest.approx(3.0, abs=1e-3)
