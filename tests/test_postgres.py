"""Integration & concurrency tests for PostgreSQL backends."""

from __future__ import annotations

import asyncio
import math
import os
import time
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
    AsyncBackend,
    AsyncMemoryBackend,
    AsyncPostgresBackend,
    AsyncRateLimiter,
    CostExceedsCapacityError,
    MemoryBackend,
    PostgresBackend,
    RateLimiter,
    RateLimitResult,
    SyncBackend,
)

PG_DSN = os.environ.get(
    "TOKENCASK_PG_DSN",
    "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
)


@pytest.fixture
def key_prefix() -> str:
    return f"tg_pg_test:{uuid.uuid4().hex[:10]}:"


@pytest.fixture
def pg_pool(key_prefix: str) -> Generator[ConnectionPool[Any], None, None]:
    pool: ConnectionPool[Any] = ConnectionPool(PG_DSN, min_size=1, max_size=35, open=True)
    backend = PostgresBackend(pool)
    backend.init_schema()
    try:
        yield pool
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM rate_limits WHERE key LIKE %s", (f"{key_prefix}%",))
        pool.close()


@pytest_asyncio.fixture
async def async_pg_pool(key_prefix: str) -> AsyncGenerator[AsyncConnectionPool[Any], None]:
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        PG_DSN, min_size=1, max_size=25, open=False
    )
    await pool.open()
    backend = AsyncPostgresBackend(pool)
    await backend.init_schema()
    try:
        yield pool
    finally:
        async with pool.connection() as conn:
            await conn.execute("DELETE FROM rate_limits WHERE key LIKE %s", (f"{key_prefix}%",))
        await pool.close()


def test_postgres_protocols_and_validation(pg_pool: ConnectionPool[Any]) -> None:
    backend = PostgresBackend(pg_pool)
    assert isinstance(backend, SyncBackend)

    with pytest.raises(TypeError, match="ConnectionPool"):
        PostgresBackend("not-a-pool")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ConnectionPool"):
        AsyncPostgresBackend("not-a-pool")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        backend.allow("", 10.0, 1.0, 1.0)
    with pytest.raises(TypeError, match="str"):
        backend.allow(123, 10.0, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(CostExceedsCapacityError):
        backend.allow("k", 10.0, 1.0, 11.0)


def test_postgres_allow_no_mutate_on_reject_peek_and_raw_conn(
    pg_pool: ConnectionPool[Any],
    key_prefix: str,
) -> None:
    backend = PostgresBackend(pg_pool)
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=1e-6, key_prefix=key_prefix)

    # Peek on unseen key must NOT insert a row.
    peek = limiter.allow("u1", cost=0.0)
    assert peek.allowed is True
    assert peek.remaining == 10.0
    with pg_pool.connection() as conn:
        row = conn.execute("SELECT 1 FROM rate_limits WHERE key = %s", (f"{key_prefix}u1",)).fetchone()
        assert row is None

    # First deduction inserts the row.
    first = limiter.allow("u1", cost=6.0)
    assert first.allowed is True
    assert first.remaining == pytest.approx(4.0, abs=1e-3)

    with pg_pool.connection() as conn:
        before_row = conn.execute(
            "SELECT ctid, tokens, last_refill, expires_at FROM rate_limits WHERE key = %s",
            (f"{key_prefix}u1",),
        ).fetchone()
    assert before_row is not None

    # Rejection must NOT write a new MVCC tuple (ctid, tokens, last_refill, expires_at unchanged).
    rejected = limiter.allow("u1", cost=8.0)
    assert rejected.allowed is False
    assert rejected.remaining == pytest.approx(4.0, abs=1e-3)
    assert rejected.retry_after == pytest.approx(4.0 / 1e-6, rel=1e-2)

    with pg_pool.connection() as conn:
        after_row = conn.execute(
            "SELECT ctid, tokens, last_refill, expires_at FROM rate_limits WHERE key = %s",
            (f"{key_prefix}u1",),
        ).fetchone()
    assert after_row == before_row

    # Also verify raw psycopg.Connection works with both autocommit=False and autocommit=True.
    with psycopg.connect(PG_DSN) as raw_conn:
        raw_limiter = RateLimiter(
            PostgresBackend(raw_conn),
            capacity=10.0,
            refill_rate=1.0,
            key_prefix=key_prefix,
        )
        assert raw_limiter.allow("raw-conn-key", cost=3.0).remaining == pytest.approx(7.0, abs=1e-2)

    with psycopg.connect(PG_DSN, autocommit=True) as auto_conn:
        auto_limiter = RateLimiter(
            PostgresBackend(auto_conn),
            capacity=10.0,
            refill_rate=1.0,
            key_prefix=key_prefix,
        )
        assert auto_limiter.allow("auto-conn-key", cost=4.0).remaining == pytest.approx(
            6.0, abs=1e-2
        )


def test_postgres_refill_accuracy_with_clock_timestamp(
    pg_pool: ConnectionPool[Any],
    key_prefix: str,
) -> None:
    limiter = RateLimiter(
        PostgresBackend(pg_pool),
        capacity=10.0,
        refill_rate=20.0,
        key_prefix=key_prefix,
    )

    # Inside one explicit DB transaction, NOW() stays frozen while clock_timestamp() advances.
    with pg_pool.connection() as conn, conn.transaction():
        conn_limiter = RateLimiter(
            PostgresBackend(conn),
            capacity=10.0,
            refill_rate=20.0,
            key_prefix=key_prefix,
        )
        tx_now_1 = conn.execute("SELECT NOW()").fetchone()
        conn_limiter.allow("tx-refill", cost=10.0)
        t_after_drain = time.monotonic()
        time.sleep(0.12)
        t_before_peek = time.monotonic()
        peek = conn_limiter.allow("tx-refill", cost=0.0)
        t_after_peek = time.monotonic()
        tx_now_2 = conn.execute("SELECT NOW()").fetchone()
        assert tx_now_1 == tx_now_2

    min_exp = min(10.0, max(0.0, t_before_peek - t_after_drain) * 20.0)
    max_exp = min(10.0, max(0.0, t_after_peek - t_after_drain) * 20.0)
    assert min_exp - 0.2 <= peek.remaining <= max_exp + 0.2

    # Separate pool check: refill caps cleanly at capacity.
    limiter.allow("cap-key", cost=2.0)
    time.sleep(0.15)
    assert limiter.allow("cap-key", cost=0.0).remaining == 10.0


def test_postgres_llm_consume_max_debt_refund_and_reconcile(
    pg_pool: ConnectionPool[Any],
    key_prefix: str,
) -> None:
    limiter = RateLimiter(
        PostgresBackend(pg_pool),
        capacity=100.0,
        refill_rate=1e-6,
        max_debt=25.0,
        key_prefix=key_prefix,
    )

    # Unseen refund must be a no-op without inserting a row.
    unseen = limiter.refund("unseen-refund", amount=20.0)
    assert unseen.remaining == 100.0
    with pg_pool.connection() as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM rate_limits WHERE key = %s", (f"{key_prefix}unseen-refund",)
            ).fetchone()
            is None
        )

    limiter.allow("llm", cost=60.0)
    down = limiter.reconcile("llm", estimated=60.0, actual=20.0)
    assert down.remaining == pytest.approx(80.0, abs=1e-2)

    eq = limiter.reconcile("llm", estimated=20.0, actual=20.0)
    assert eq.remaining == pytest.approx(80.0, abs=1e-2)

    up = limiter.reconcile("llm", estimated=10.0, actual=150.0)
    assert up.remaining == pytest.approx(-25.0, abs=1e-2)

    blocked = limiter.allow("llm", cost=5.0)
    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(30.0 / 1e-6, rel=1e-2)

    capped = limiter.refund("llm", amount=500.0)
    assert capped.remaining == 100.0

    # Unseen zero-cost consume/refund must not insert rows; unbounded debt allows < -capacity.
    assert limiter.consume("unseen-zero", cost=0.0).remaining == 100.0
    assert limiter.refund("unseen-zero", amount=0.0).remaining == 100.0
    unbounded = RateLimiter(
        PostgresBackend(pg_pool),
        capacity=10.0,
        refill_rate=1e-6,
        max_debt=None,
        key_prefix=key_prefix,
    )
    assert unbounded.consume("unbounded", cost=25.0).remaining == pytest.approx(-15.0, abs=1e-2)

    # Deep debt (max_debt > capacity) must extend expires_at to cover full debt repayment.
    debt_limiter = RateLimiter(
        PostgresBackend(pg_pool),
        capacity=10.0,
        refill_rate=1.0,
        max_debt=100.0,
        key_prefix=key_prefix,
    )
    debt_limiter.consume("deep-debt-ttl", cost=90.0)  # remaining = -80 -> deficit = 90 -> TTL = 180s
    with pg_pool.connection() as conn:
        ttl_row = conn.execute(
            "SELECT EXTRACT(EPOCH FROM (expires_at - clock_timestamp())) "
            "FROM rate_limits WHERE key = %s",
            (f"{key_prefix}deep-debt-ttl",),
        ).fetchone()
    assert ttl_row is not None
    assert float(ttl_row[0]) > 150.0

    # max_debt=0.0 normalizes -0.0 cleanly.
    zero_debt = RateLimiter(
        PostgresBackend(pg_pool),
        capacity=10.0,
        refill_rate=1e-6,
        max_debt=0.0,
        key_prefix=key_prefix,
    )
    res = zero_debt.consume("zero-debt", cost=25.0)
    assert res.remaining == 0.0
    assert math.copysign(1.0, res.remaining) > 0.0


def test_postgres_cleanup_expired(pg_pool: ConnectionPool[Any], key_prefix: str) -> None:
    backend = PostgresBackend(pg_pool)
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=1.0, key_prefix=key_prefix)

    limiter.allow("active-key", cost=1.0)
    limiter.allow("expired-key", cost=1.0)

    # Force one row into the past to verify cleanup_expired() removes only expired rows.
    with pg_pool.connection() as conn:
        conn.execute(
            "UPDATE rate_limits SET expires_at = clock_timestamp() - interval '10 seconds' "
            "WHERE key = %s",
            (f"{key_prefix}expired-key",),
        )

    removed = backend.cleanup_expired()
    assert removed >= 1

    with pg_pool.connection() as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM rate_limits WHERE key = %s", (f"{key_prefix}expired-key",)
            ).fetchone()
            is None
        )
        assert (
            conn.execute(
                "SELECT 1 FROM rate_limits WHERE key = %s", (f"{key_prefix}active-key",)
            ).fetchone()
            is not None
        )


def test_postgres_30_threads_concurrency_atomicity(
    pg_pool: ConnectionPool[Any],
    key_prefix: str,
) -> None:
    """30 threads hit the same Postgres row simultaneously; exactly 15 must succeed."""
    limiter = RateLimiter(
        PostgresBackend(pg_pool),
        capacity=15.0,
        refill_rate=1e-6,
        key_prefix=key_prefix,
    )
    num_threads = 30
    barrier = Barrier(num_threads, timeout=15.0)

    def worker() -> RateLimitResult:
        barrier.wait()
        return limiter.allow("hot-pg-key", cost=1.0)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        results = [f.result() for f in [pool.submit(worker) for _ in range(num_threads)]]

    assert sum(1 for r in results if r.allowed) == 15
    assert sum(1 for r in results if not r.allowed) == 15


@pytest.mark.asyncio
async def test_async_postgres_concurrency_cleanup_and_fallback(
    async_pg_pool: AsyncConnectionPool[Any],
    key_prefix: str,
) -> None:
    backend = AsyncPostgresBackend(async_pg_pool)
    assert isinstance(backend, AsyncBackend)

    limiter = AsyncRateLimiter(
        backend,
        capacity=10.0,
        refill_rate=1e-6,
        max_debt=10.0,
        key_prefix=key_prefix,
    )

    results = await asyncio.gather(*[limiter.allow("async-hot", cost=1.0) for _ in range(20)])
    assert sum(1 for r in results if r.allowed) == 10
    assert sum(1 for r in results if not r.allowed) == 10

    await limiter.allow("async-llm", cost=8.0)
    reconciled = await limiter.reconcile("async-llm", estimated=8.0, actual=3.0)
    assert reconciled.remaining == pytest.approx(7.0, abs=1e-2)

    # Verify async cleanup_expired() actually removes expired rows.
    await limiter.allow("async-expired", cost=1.0)
    async with async_pg_pool.connection() as conn:
        await conn.execute(
            "UPDATE rate_limits SET expires_at = clock_timestamp() - interval '10 seconds' "
            "WHERE key = %s",
            (f"{key_prefix}async-expired",),
        )
    assert await backend.cleanup_expired() >= 1
    async with async_pg_pool.connection() as conn:
        assert (
            await (
                await conn.execute(
                    "SELECT 1 FROM rate_limits WHERE key = %s", (f"{key_prefix}async-expired",)
                )
            ).fetchone()
            is None
        )

    # Real disconnect resilience via unreachable port + fail_open=True/False.
    dead_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        "postgresql://postgres:postgres@127.0.0.1:5499/postgres?connect_timeout=1",
        min_size=0,
        max_size=2,
        open=False,
        timeout=0.2,
    )
    await dead_pool.open(wait=False)
    try:
        fb_limiter = AsyncRateLimiter(
            AsyncPostgresBackend(dead_pool),
            capacity=10.0,
            refill_rate=1e-6,
            fallback=AsyncMemoryBackend(),
            key_prefix=key_prefix,
        )
        res = await fb_limiter.allow("dead-pg", cost=3.0)
        assert res.allowed is True
        assert res.remaining == pytest.approx(7.0, abs=1e-3)
    finally:
        await dead_pool.close()

    # Sync fallback and fail_open=True / fail_open=False when Postgres connection is unusable.
    closed_conn = psycopg.connect(PG_DSN)
    closed_conn.close()
    sync_fb = RateLimiter(
        PostgresBackend(closed_conn),
        capacity=10.0,
        refill_rate=1e-6,
        fallback=MemoryBackend(),
        key_prefix=key_prefix,
    )
    assert sync_fb.allow("closed-pg-conn", cost=2.0).remaining == pytest.approx(8.0, abs=1e-3)

    sync_open = RateLimiter(
        PostgresBackend(closed_conn),
        capacity=10.0,
        refill_rate=1.0,
        fail_open=True,
        key_prefix=key_prefix,
    )
    assert sync_open.allow("closed-pg-open", cost=2.0).allowed is True

    sync_closed = RateLimiter(
        PostgresBackend(closed_conn),
        capacity=10.0,
        refill_rate=1.0,
        fail_open=False,
        key_prefix=key_prefix,
    )
    with pytest.raises(psycopg.OperationalError):
        sync_closed.allow("closed-pg-err", cost=2.0)
