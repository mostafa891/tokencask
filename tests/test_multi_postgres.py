"""Integration & concurrency tests for PostgreSQL atomic multi-limit operations."""

from __future__ import annotations

import asyncio
import math
import os
import uuid
from collections.abc import AsyncGenerator, Generator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import psycopg
import pytest
import pytest_asyncio
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from tokencask import (
    AsyncMultiBackend,
    AsyncPostgresBackend,
    CostExceedsCapacityError,
    PostgresBackend,
    SyncMultiBackend,
)

PG_DSN = os.environ.get(
    "TOKENCASK_PG_DSN",
    "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
)


@pytest.fixture
def key_prefix() -> str:
    return f"tg_mpg_test:{uuid.uuid4().hex[:10]}:"


@pytest.fixture
def pg_pool(key_prefix: str) -> Generator[ConnectionPool[Any], None, None]:
    pool: ConnectionPool[Any] = ConnectionPool(PG_DSN, min_size=1, max_size=35, open=True)
    PostgresBackend(pool).init_schema()
    try:
        yield pool
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM rate_limits WHERE key LIKE %s", (f"{key_prefix}%",))
        pool.close()


@pytest_asyncio.fixture
async def async_pg_pool(
    key_prefix: str,
) -> AsyncGenerator[AsyncConnectionPool[Any], None]:
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        PG_DSN, min_size=1, max_size=20, open=False
    )
    await pool.open()
    await AsyncPostgresBackend(pool).init_schema()
    try:
        yield pool
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM rate_limits WHERE key LIKE %s", (f"{key_prefix}%",))
        await pool.close()


def test_postgres_multi_protocols_validation_and_raw_conns(
    pg_pool: ConnectionPool[Any], key_prefix: str
) -> None:
    backend = PostgresBackend(pg_pool)
    assert isinstance(backend, SyncMultiBackend)
    assert backend.allow_many([]) == []
    assert backend.consume_many([]) == []
    assert backend.refund_many([]) == []

    rpm_key = f"{key_prefix}{{u1}}:rpm"
    tpm_key = f"{key_prefix}{{u1}}:tpm"

    with pytest.raises(ValueError, match="duplicate key"):
        backend.allow_many([(rpm_key, 10.0, 1.0, 1.0), (rpm_key, 10.0, 1.0, 1.0)])
    with pytest.raises(CostExceedsCapacityError):
        backend.allow_many([(rpm_key, 10.0, 1e-6, 1.0), (tpm_key, 5.0, 1e-6, 6.0)])
    with pytest.raises(ValueError):
        backend.allow_many([("", 10.0, 1.0, 1.0)])
    with pytest.raises(ValueError):
        backend.allow_many([(rpm_key, 10.0, math.nan, 1.0)])
    with pytest.raises(ValueError):
        backend.consume_many([(rpm_key, 10.0, 1.0, 1.0, -5.0)])
    with pytest.raises(ValueError):
        backend.refund_many([(rpm_key, 10.0, 1.0, -1.0)])

    # Raw connections with both autocommit=True and autocommit=False.
    for ac in (True, False):
        with psycopg.connect(PG_DSN, autocommit=ac) as raw_conn:
            raw_backend = PostgresBackend(raw_conn)
            k1 = f"{key_prefix}raw_{ac}:rpm"
            k2 = f"{key_prefix}raw_{ac}:tpm"
            res = raw_backend.allow_many([(k1, 10.0, 1e-6, 2.0), (k2, 100.0, 1e-6, 25.0)])
            assert res[0].remaining == pytest.approx(8.0, abs=1e-3)
            assert res[1].remaining == pytest.approx(75.0, abs=1e-3)


def test_postgres_allow_many_all_or_nothing_and_zero_write_ctid(
    pg_pool: ConnectionPool[Any], key_prefix: str
) -> None:
    backend = PostgresBackend(pg_pool)
    rpm_key = f"{key_prefix}{{u}}:rpm"
    tpm_key = f"{key_prefix}{{u}}:tpm"

    # Seed TPM to 50 remaining; RPM is peeked (must NOT insert a row).
    init = backend.allow_many([(rpm_key, 10.0, 1e-6, 0.0), (tpm_key, 100.0, 1e-6, 50.0)])
    assert init[0].allowed is True
    assert init[1].allowed is True

    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM rate_limits WHERE key = %s", (rpm_key,)).fetchone() == (0,)
        ctid_before = conn.execute(
            "SELECT ctid::TEXT FROM rate_limits WHERE key = %s", (tpm_key,)
        ).fetchone()
    assert ctid_before is not None

    # RPM passes (1 <= 10) while TPM fails (80 > 50).
    # Zero writes: RPM row stays absent AND TPM ctid stays unchanged (zero MVCC dead tuples).
    denied = backend.allow_many([(rpm_key, 10.0, 1e-6, 1.0), (tpm_key, 100.0, 1e-6, 80.0)])
    assert denied[0].allowed is True
    assert denied[0].remaining == pytest.approx(10.0, abs=1e-3)
    assert denied[1].allowed is False
    assert denied[1].remaining == pytest.approx(50.0, abs=1e-3)

    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM rate_limits WHERE key = %s", (rpm_key,)).fetchone() == (0,)
        ctid_after = conn.execute(
            "SELECT ctid::TEXT FROM rate_limits WHERE key = %s", (tpm_key,)
        ).fetchone()
    assert ctid_after == ctid_before

    # Fitting request persists both atomically.
    ok = backend.allow_many([(rpm_key, 10.0, 1e-6, 1.0), (tpm_key, 100.0, 1e-6, 40.0)])
    assert ok[0].allowed is True
    assert ok[0].remaining == pytest.approx(9.0, abs=1e-3)
    assert ok[1].allowed is True
    assert ok[1].remaining == pytest.approx(10.0, abs=1e-3)


def test_postgres_consume_many_and_refund_many(
    pg_pool: ConnectionPool[Any], key_prefix: str
) -> None:
    backend = PostgresBackend(pg_pool)
    rpm_key = f"{key_prefix}{{c}}:rpm"
    tpm_key = f"{key_prefix}{{c}}:tpm"
    peek_key = f"{key_prefix}{{c}}:peek"
    ghost_key = f"{key_prefix}{{c}}:ghost"

    consumed = backend.consume_many(
        [
            (rpm_key, 10.0, 1.0, 10.0, 0.0),  # max_debt=0 -> normalizes -0.0
            (tpm_key, 100.0, 1.0, 150.0, 30.0),  # clamped at -30.0
            (peek_key, 50.0, 1.0, 0.0, None),  # read-only, no insert
        ]
    )
    assert consumed[0].remaining == 0.0
    assert not math.copysign(1.0, consumed[0].remaining) < 0.0
    assert consumed[1].remaining == pytest.approx(-30.0, abs=1e-2)

    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM rate_limits WHERE key = %s", (peek_key,)).fetchone() == (0,)
        ttl_row = conn.execute(
            "SELECT EXTRACT(EPOCH FROM (expires_at - last_refill)) FROM rate_limits WHERE key = %s",
            (tpm_key,),
        ).fetchone()
    assert ttl_row is not None
    # Debt-aware expires_at covers deficit (100 + 30) * 2s = 260s.
    assert float(ttl_row[0]) >= 259.0

    # Pure and mixed cost=0.0 peek on indebted bucket must stay allowed=True.
    pure_peek = backend.allow_many([(tpm_key, 100.0, 1.0, 0.0)])
    assert pure_peek[0].allowed is True
    assert pure_peek[0].remaining < 0.0
    assert pure_peek[0].retry_after == 0.0

    healthy_key = f"{key_prefix}{{c}}:healthy"
    mixed_peek = backend.allow_many(
        [(healthy_key, 10.0, 1.0, 1.0), (tpm_key, 100.0, 1.0, 0.0)]
    )
    assert mixed_peek[0].allowed is True
    assert mixed_peek[1].allowed is True

    # Partial refund on deeply indebted bucket must preserve debt-aware expires_at.
    deep_key = f"{key_prefix}{{c}}:deep"
    backend.consume_many([(deep_key, 100.0, 1.0, 600.0, None)])
    backend.refund_many([(deep_key, 100.0, 1.0, 10.0)])
    with pg_pool.connection() as conn:
        deep_ttl = conn.execute(
            "SELECT EXTRACT(EPOCH FROM (expires_at - last_refill)) FROM rate_limits WHERE key = %s",
            (deep_key,),
        ).fetchone()
    assert deep_ttl is not None
    assert float(deep_ttl[0]) >= 1100.0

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
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM rate_limits WHERE key = %s", (ghost_key,)).fetchone() == (0,)


def test_postgres_30_threads_opposite_order_deadlock_free_and_atomic(
    pg_pool: ConnectionPool[Any], key_prefix: str
) -> None:
    backend = PostgresBackend(pg_pool)
    rpm_key = f"{key_prefix}{{hot}}:rpm"
    tpm_key = f"{key_prefix}{{hot}}:tpm"
    workers = 30
    barrier = Barrier(workers)

    def worker(idx: int) -> bool:
        barrier.wait()
        if idx % 2 == 0:
            items = [(rpm_key, 20.0, 1e-6, 1.0), (tpm_key, 1500.0, 1e-6, 100.0)]
        else:
            items = [(tpm_key, 1500.0, 1e-6, 100.0), (rpm_key, 20.0, 1e-6, 1.0)]
        return all(r.allowed for r in backend.allow_many(items))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(worker, range(workers)))

    assert sum(outcomes) == 15
    remaining = backend.allow_many([(rpm_key, 20.0, 1e-6, 0.0), (tpm_key, 1500.0, 1e-6, 0.0)])
    assert remaining[0].remaining == pytest.approx(5.0, abs=1e-3)
    assert remaining[1].remaining == pytest.approx(0.0, abs=1e-3)


@pytest.mark.asyncio
async def test_async_postgres_multi_concurrency_consume_and_refund(
    async_pg_pool: AsyncConnectionPool[Any], key_prefix: str
) -> None:
    backend = AsyncPostgresBackend(async_pg_pool)
    assert isinstance(backend, AsyncMultiBackend)
    rpm_key = f"{key_prefix}{{apg}}:rpm"
    tpm_key = f"{key_prefix}{{apg}}:tpm"

    results = await asyncio.gather(
        *[
            backend.allow_many([(rpm_key, 10.0, 1e-6, 1.0), (tpm_key, 500.0, 1e-6, 100.0)])
            for _ in range(12)
        ]
    )
    assert sum(1 for res in results if all(r.allowed for r in res)) == 5

    peek = await backend.allow_many([(rpm_key, 10.0, 1e-6, 0.0), (tpm_key, 500.0, 1e-6, 0.0)])
    assert peek[0].remaining == pytest.approx(5.0, abs=1e-3)
    assert peek[1].remaining == pytest.approx(0.0, abs=1e-3)

    await backend.consume_many([(rpm_key, 10.0, 1e-6, 10.0, 2.0)])
    refunded = await backend.refund_many([(rpm_key, 10.0, 1e-6, 5.0)])
    assert refunded[0].remaining == pytest.approx(3.0, abs=1e-3)

    # Async raw connections with both autocommit=True and autocommit=False.
    for ac in (True, False):
        async with await psycopg.AsyncConnection.connect(PG_DSN, autocommit=ac) as raw_conn:
            raw_backend = AsyncPostgresBackend(raw_conn)
            k1 = f"{key_prefix}araw_{ac}:rpm"
            k2 = f"{key_prefix}araw_{ac}:tpm"
            res = await raw_backend.allow_many([(k1, 10.0, 1e-6, 2.0), (k2, 100.0, 1e-6, 25.0)])
            assert res[0].remaining == pytest.approx(8.0, abs=1e-3)
            assert res[1].remaining == pytest.approx(75.0, abs=1e-3)
