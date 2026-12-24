"""Simulator 03: PostgreSQL Atomic Upsert Backend + Cleanup.

Requires local PostgreSQL on 127.0.0.1:5432 (`docker start tg-pg`).
Run:
    uv run python examples/03_postgres_sim.py
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from psycopg_pool import ConnectionPool

from tokencask import PostgresBackend, RateLimiter

PG_DSN = os.environ.get(
    "TOKENCASK_PG_DSN",
    "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
)


def main() -> None:
    prefix = f"sim_pg:{uuid.uuid4().hex[:8]}:"
    pool: ConnectionPool[Any] = ConnectionPool(PG_DSN, min_size=1, max_size=5, open=True)
    backend = PostgresBackend(pool)
    backend.init_schema()

    try:
        limiter = RateLimiter(
            backend=backend,
            capacity=50.0,
            refill_rate=5.0,
            key_prefix=prefix,
        )
        r1 = limiter.allow("customer:99", cost=20.0)
        r2 = limiter.reconcile("customer:99", estimated=20.0, actual=8.0)
        r3 = limiter.allow("customer:99", cost=45.0)

        print(f"Allow(20)       : allowed={r1.allowed}, remaining={r1.remaining:.2f}")
        print(f"Reconcile(8)    : allowed={r2.allowed}, remaining={r2.remaining:.2f}")
        print(
            f"Allow(45)       : allowed={r3.allowed}, remaining={r3.remaining:.2f}, "
            f"retry_after={r3.retry_after:.2f}s"
        )
        removed = backend.cleanup_expired()
        print(f"Expired rows cleaned: {removed}")
    finally:
        with pool.connection() as conn:
            conn.execute("DELETE FROM rate_limits WHERE key LIKE %s", (f"{prefix}%",))
        pool.close()


if __name__ == "__main__":
    main()
