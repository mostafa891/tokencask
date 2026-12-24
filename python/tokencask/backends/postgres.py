"""Distributed PostgreSQL rate limiting backends via single atomic SQL upsert."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Union, cast

from tokencask.core.models import RateLimitResult, validate_params

if TYPE_CHECKING:
    from psycopg import AsyncConnection, Connection
    from psycopg.abc import QueryNoTemplate
    from psycopg_pool import AsyncConnectionPool, ConnectionPool

    SyncConnOrPool = Union[Connection[Any], ConnectionPool[Any]]
    AsyncConnOrPool = Union[AsyncConnection[Any], AsyncConnectionPool[Any]]

_MIN_FINITE_TOKENS = -8.988465674311579e307  # Matches Rust f64::MIN / 2.0
_MAX_TTL_SECONDS = 315_360_000.0  # 10 years

_INIT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rate_limits (
    key TEXT PRIMARY KEY,
    tokens DOUBLE PRECISION NOT NULL,
    last_refill TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    last_allowed BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE INDEX IF NOT EXISTS idx_rate_limits_expires_at ON rate_limits (expires_at);
"""

_CLEANUP_EXPIRED_SQL = """
DELETE FROM rate_limits WHERE expires_at < clock_timestamp();
"""

_PEEK_SQL = """
SELECT LEAST(
    %(capacity)s::DOUBLE PRECISION,
    tokens
    + GREATEST(0.0, EXTRACT(EPOCH FROM (clock_timestamp() - last_refill)))
    * %(refill_rate)s::DOUBLE PRECISION
)
FROM rate_limits
WHERE key = %(key)s;
"""

_ALLOW_SQL = """
WITH ts AS (SELECT clock_timestamp() AS now),
upsert AS (
    INSERT INTO rate_limits (key, tokens, last_refill, expires_at, last_allowed)
    SELECT
        %(key)s,
        %(capacity)s::DOUBLE PRECISION - %(cost)s::DOUBLE PRECISION,
        ts.now,
        ts.now + make_interval(secs => %(ttl_secs)s::DOUBLE PRECISION),
        TRUE
    FROM ts
    ON CONFLICT (key) DO UPDATE SET
        last_allowed = TRUE,
        tokens = LEAST(
            %(capacity)s::DOUBLE PRECISION,
            rate_limits.tokens
            + GREATEST(
                0.0,
                EXTRACT(EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill))
            )
            * %(refill_rate)s::DOUBLE PRECISION
        ) - %(cost)s::DOUBLE PRECISION,
        last_refill = EXCLUDED.last_refill,
        expires_at = EXCLUDED.expires_at
    WHERE LEAST(
        %(capacity)s::DOUBLE PRECISION,
        rate_limits.tokens
        + GREATEST(
            0.0,
            EXTRACT(EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill))
        )
        * %(refill_rate)s::DOUBLE PRECISION
    ) >= %(cost)s::DOUBLE PRECISION
    RETURNING tokens
)
SELECT TRUE AS allowed, upsert.tokens
FROM upsert
UNION ALL
SELECT
    FALSE AS allowed,
    LEAST(
        %(capacity)s::DOUBLE PRECISION,
        r.tokens
        + GREATEST(0.0, EXTRACT(EPOCH FROM (ts.now - r.last_refill)))
        * %(refill_rate)s::DOUBLE PRECISION
    )
FROM rate_limits r
CROSS JOIN ts
WHERE r.key = %(key)s
  AND NOT EXISTS (SELECT 1 FROM upsert);
"""

_CONSUME_SQL = """
WITH ts AS (SELECT clock_timestamp() AS now)
INSERT INTO rate_limits (key, tokens, last_refill, expires_at, last_allowed)
SELECT
    %(key)s,
    CASE
        WHEN %(capacity)s::DOUBLE PRECISION
             <= (%(min_tokens)s::DOUBLE PRECISION + %(cost)s::DOUBLE PRECISION)
        THEN %(min_tokens)s::DOUBLE PRECISION
        ELSE %(capacity)s::DOUBLE PRECISION - %(cost)s::DOUBLE PRECISION
    END,
    ts.now,
    ts.now + make_interval(secs => %(insert_ttl_secs)s::DOUBLE PRECISION),
    TRUE
FROM ts
ON CONFLICT (key) DO UPDATE SET
    tokens = CASE
        WHEN LEAST(
            %(capacity)s::DOUBLE PRECISION,
            rate_limits.tokens
            + GREATEST(0.0, EXTRACT(EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill)))
            * %(refill_rate)s::DOUBLE PRECISION
        ) <= (%(min_tokens)s::DOUBLE PRECISION + %(cost)s::DOUBLE PRECISION)
        THEN %(min_tokens)s::DOUBLE PRECISION
        ELSE LEAST(
            %(capacity)s::DOUBLE PRECISION,
            rate_limits.tokens
            + GREATEST(0.0, EXTRACT(EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill)))
            * %(refill_rate)s::DOUBLE PRECISION
        ) - %(cost)s::DOUBLE PRECISION
    END,
    last_refill = EXCLUDED.last_refill,
    expires_at = EXCLUDED.last_refill + make_interval(
        secs => CASE
            WHEN (
                CASE
                    WHEN LEAST(
                        %(capacity)s::DOUBLE PRECISION,
                        rate_limits.tokens
                        + GREATEST(
                            0.0,
                            EXTRACT(EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill))
                        )
                        * %(refill_rate)s::DOUBLE PRECISION
                    ) <= (%(min_tokens)s::DOUBLE PRECISION + %(cost)s::DOUBLE PRECISION)
                    THEN %(min_tokens)s::DOUBLE PRECISION
                    ELSE LEAST(
                        %(capacity)s::DOUBLE PRECISION,
                        rate_limits.tokens
                        + GREATEST(
                            0.0,
                            EXTRACT(EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill))
                        )
                        * %(refill_rate)s::DOUBLE PRECISION
                    ) - %(cost)s::DOUBLE PRECISION
                END
            ) <= -1e15
            OR (
                %(capacity)s::DOUBLE PRECISION - LEAST(
                    0.0,
                    CASE
                        WHEN LEAST(
                            %(capacity)s::DOUBLE PRECISION,
                            rate_limits.tokens
                            + GREATEST(
                                0.0,
                                EXTRACT(
                                    EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill)
                                )
                            )
                            * %(refill_rate)s::DOUBLE PRECISION
                        ) <= (%(min_tokens)s::DOUBLE PRECISION + %(cost)s::DOUBLE PRECISION)
                        THEN %(min_tokens)s::DOUBLE PRECISION
                        ELSE LEAST(
                            %(capacity)s::DOUBLE PRECISION,
                            rate_limits.tokens
                            + GREATEST(
                                0.0,
                                EXTRACT(
                                    EPOCH FROM (EXCLUDED.last_refill - rate_limits.last_refill)
                                )
                            )
                            * %(refill_rate)s::DOUBLE PRECISION
                        ) - %(cost)s::DOUBLE PRECISION
                    END
                )
            ) >= %(max_ttl_deficit)s::DOUBLE PRECISION
            THEN 315360000.0
            ELSE GREATEST(
                1.0,
                (
                    (
                        %(capacity)s::DOUBLE PRECISION - LEAST(
                            0.0,
                            CASE
                                WHEN LEAST(
                                    %(capacity)s::DOUBLE PRECISION,
                                    rate_limits.tokens
                                    + GREATEST(
                                        0.0,
                                        EXTRACT(
                                            EPOCH FROM (
                                                EXCLUDED.last_refill - rate_limits.last_refill
                                            )
                                        )
                                    )
                                    * %(refill_rate)s::DOUBLE PRECISION
                                ) <= (%(min_tokens)s::DOUBLE PRECISION + %(cost)s::DOUBLE PRECISION)
                                THEN %(min_tokens)s::DOUBLE PRECISION
                                ELSE LEAST(
                                    %(capacity)s::DOUBLE PRECISION,
                                    rate_limits.tokens
                                    + GREATEST(
                                        0.0,
                                        EXTRACT(
                                            EPOCH FROM (
                                                EXCLUDED.last_refill - rate_limits.last_refill
                                            )
                                        )
                                    )
                                    * %(refill_rate)s::DOUBLE PRECISION
                                ) - %(cost)s::DOUBLE PRECISION
                            END
                        )
                    ) / %(refill_rate)s::DOUBLE PRECISION
                ) * 2.0
            )
        END
    ),
    last_allowed = TRUE
RETURNING tokens;
"""

_REFUND_SQL = """
WITH ts AS (SELECT clock_timestamp() AS now)
UPDATE rate_limits
SET
    tokens = CASE
        WHEN LEAST(
            %(capacity)s::DOUBLE PRECISION,
            rate_limits.tokens
            + GREATEST(0.0, EXTRACT(EPOCH FROM (ts.now - rate_limits.last_refill)))
            * %(refill_rate)s::DOUBLE PRECISION
        ) >= (%(capacity)s::DOUBLE PRECISION - %(amount)s::DOUBLE PRECISION)
        THEN %(capacity)s::DOUBLE PRECISION
        ELSE LEAST(
            %(capacity)s::DOUBLE PRECISION,
            rate_limits.tokens
            + GREATEST(0.0, EXTRACT(EPOCH FROM (ts.now - rate_limits.last_refill)))
            * %(refill_rate)s::DOUBLE PRECISION
        ) + %(amount)s::DOUBLE PRECISION
    END,
    last_refill = ts.now,
    expires_at = ts.now + make_interval(secs => %(ttl_secs)s::DOUBLE PRECISION),
    last_allowed = TRUE
FROM ts
WHERE rate_limits.key = %(key)s
RETURNING rate_limits.tokens;
"""


def _validate_key(key: str) -> None:
    if not isinstance(key, str):
        raise TypeError("key must be a str")
    if not key:
        raise ValueError("key must not be empty")


def _compute_ttl_secs(capacity: float, refill_rate: float, tokens: float = 0.0) -> float:
    deficit = float(capacity) - min(0.0, float(tokens))
    return min(_MAX_TTL_SECONDS, max(1.0, (deficit / float(refill_rate)) * 2.0))


def _build_consume_params(
    key: str,
    capacity: float,
    refill_rate: float,
    cost: float,
    max_debt: float | None,
) -> dict[str, Any]:
    min_tokens = -float(max_debt) if max_debt is not None else _MIN_FINITE_TOKENS
    if min_tokens == 0.0:
        min_tokens = 0.0
    clamped_min = max(_MIN_FINITE_TOKENS, min_tokens)
    insert_tokens = max(clamped_min, float(capacity) - float(cost))
    max_ttl_deficit = min(1e300, 157_680_000.0 * float(refill_rate))
    return {
        "key": key,
        "capacity": float(capacity),
        "refill_rate": float(refill_rate),
        "cost": float(cost),
        "min_tokens": clamped_min,
        "insert_ttl_secs": _compute_ttl_secs(capacity, refill_rate, insert_tokens),
        "max_ttl_deficit": max_ttl_deficit,
    }


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _build_peek_result(row: tuple[Any, ...] | None, capacity: float, refill_rate: float) -> RateLimitResult:
    if row is None:
        return RateLimitResult(
            allowed=True,
            limit=float(capacity),
            remaining=float(capacity),
            retry_after=0.0,
            reset_after=0.0,
        )
    current = _normalize_zero(float(row[0]))
    reset_after = max(0.0, (float(capacity) - current) / float(refill_rate))
    return RateLimitResult(
        allowed=True,
        limit=float(capacity),
        remaining=current,
        retry_after=0.0,
        reset_after=reset_after,
    )


def _build_allow_result(
    row: tuple[Any, ...],
    capacity: float,
    refill_rate: float,
    cost: float,
) -> RateLimitResult:
    allowed = bool(row[0])
    remaining = _normalize_zero(float(row[1]))
    reset_after = max(0.0, (float(capacity) - remaining) / float(refill_rate))
    retry_after = 0.0 if allowed else max(0.0, (float(cost) - remaining) / float(refill_rate))
    return RateLimitResult(
        allowed=allowed,
        limit=float(capacity),
        remaining=remaining,
        retry_after=retry_after,
        reset_after=reset_after,
    )


def _build_mutation_result(
    remaining_raw: float,
    capacity: float,
    refill_rate: float,
) -> RateLimitResult:
    remaining = _normalize_zero(float(remaining_raw))
    reset_after = max(0.0, (float(capacity) - remaining) / float(refill_rate))
    return RateLimitResult(
        allowed=True,
        limit=float(capacity),
        remaining=remaining,
        retry_after=0.0,
        reset_after=reset_after,
    )


def _validate_conn_or_pool(conn_or_pool: Any, *, async_mode: bool) -> bool:
    is_pool = hasattr(conn_or_pool, "connection") and not hasattr(conn_or_pool, "cursor")
    is_conn = hasattr(conn_or_pool, "cursor") and hasattr(conn_or_pool, "transaction")
    if not (is_pool or is_conn):
        kind = "async " if async_mode else ""
        raise TypeError(
            f"conn_or_pool must be a {kind}psycopg Connection or ConnectionPool"
        )
    return is_pool


class PostgresBackend:
    """Synchronous PostgreSQL backend using single-round-trip atomic SQL upserts."""

    def __init__(self, conn_or_pool: SyncConnOrPool) -> None:
        self._is_pool = _validate_conn_or_pool(conn_or_pool, async_mode=False)
        self._conn_or_pool = conn_or_pool

    def _run_on_conn(
        self,
        conn: Connection[Any],
        query: QueryNoTemplate,
        params: dict[str, Any] | None,
        *,
        fetch: bool,
    ) -> Any:
        if conn.autocommit:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchone() if fetch else cur.rowcount
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchone() if fetch else cur.rowcount

    def _execute(
        self,
        query: QueryNoTemplate,
        params: dict[str, Any] | None = None,
        *,
        fetch: bool = False,
    ) -> Any:
        if self._is_pool:
            pool = cast("ConnectionPool[Any]", self._conn_or_pool)
            with pool.connection() as conn:
                return self._run_on_conn(conn, query, params, fetch=fetch)
        raw_conn = cast("Connection[Any]", self._conn_or_pool)
        return self._run_on_conn(raw_conn, query, params, fetch=fetch)

    def init_schema(self) -> None:
        """Creates the `rate_limits` table and expiration index if they do not exist."""
        self._execute(_INIT_SCHEMA_SQL, fetch=False)

    def cleanup_expired(self) -> int:
        """Deletes expired rate-limit rows and returns the number of removed rows."""
        deleted = self._execute(_CLEANUP_EXPIRED_SQL, fetch=False)
        return int(deleted) if deleted is not None and deleted >= 0 else 0

    def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=False)

        if float(cost) == 0.0:
            row = self._execute(
                _PEEK_SQL,
                {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
                fetch=True,
            )
            return _build_peek_result(row, capacity, refill_rate)

        row = self._execute(
            _ALLOW_SQL,
            {
                "key": key,
                "capacity": float(capacity),
                "refill_rate": float(refill_rate),
                "cost": float(cost),
                "ttl_secs": _compute_ttl_secs(capacity, refill_rate),
            },
            fetch=True,
        )
        assert row is not None
        return _build_allow_result(row, capacity, refill_rate, cost)

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)

        if float(cost) == 0.0:
            row = self._execute(
                _PEEK_SQL,
                {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
                fetch=True,
            )
            return _build_peek_result(row, capacity, refill_rate)

        row = self._execute(
            _CONSUME_SQL,
            _build_consume_params(key, capacity, refill_rate, cost, max_debt),
            fetch=True,
        )
        assert row is not None
        return _build_mutation_result(row[0], capacity, refill_rate)

    def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")

        if float(amount) == 0.0:
            row = self._execute(
                _PEEK_SQL,
                {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
                fetch=True,
            )
            return _build_peek_result(row, capacity, refill_rate)

        row = self._execute(
            _REFUND_SQL,
            {
                "key": key,
                "capacity": float(capacity),
                "refill_rate": float(refill_rate),
                "amount": float(amount),
                "ttl_secs": _compute_ttl_secs(capacity, refill_rate),
            },
            fetch=True,
        )
        if row is None:
            return _build_peek_result(None, capacity, refill_rate)
        return _build_mutation_result(row[0], capacity, refill_rate)


class AsyncPostgresBackend:
    """Asynchronous PostgreSQL backend using single-round-trip atomic SQL upserts."""

    def __init__(self, conn_or_pool: AsyncConnOrPool) -> None:
        self._is_pool = _validate_conn_or_pool(conn_or_pool, async_mode=True)
        self._conn_or_pool = conn_or_pool

    async def _run_on_conn(
        self,
        conn: AsyncConnection[Any],
        query: QueryNoTemplate,
        params: dict[str, Any] | None,
        *,
        fetch: bool,
    ) -> Any:
        if conn.autocommit:
            async with conn.cursor() as cur:
                await cur.execute(query, params)
                return await cur.fetchone() if fetch else cur.rowcount
        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute(query, params)
            return await cur.fetchone() if fetch else cur.rowcount

    async def _execute(
        self,
        query: QueryNoTemplate,
        params: dict[str, Any] | None = None,
        *,
        fetch: bool = False,
    ) -> Any:
        if self._is_pool:
            pool = cast("AsyncConnectionPool[Any]", self._conn_or_pool)
            async with pool.connection() as conn:
                return await self._run_on_conn(conn, query, params, fetch=fetch)
        raw_conn = cast("AsyncConnection[Any]", self._conn_or_pool)
        return await self._run_on_conn(raw_conn, query, params, fetch=fetch)

    async def init_schema(self) -> None:
        """Asynchronously creates the `rate_limits` table and expiration index."""
        await self._execute(_INIT_SCHEMA_SQL, fetch=False)

    async def cleanup_expired(self) -> int:
        """Asynchronously deletes expired rows and returns the count removed."""
        deleted = await self._execute(_CLEANUP_EXPIRED_SQL, fetch=False)
        return int(deleted) if deleted is not None and deleted >= 0 else 0

    async def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=False)

        if float(cost) == 0.0:
            row = await self._execute(
                _PEEK_SQL,
                {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
                fetch=True,
            )
            return _build_peek_result(row, capacity, refill_rate)

        row = await self._execute(
            _ALLOW_SQL,
            {
                "key": key,
                "capacity": float(capacity),
                "refill_rate": float(refill_rate),
                "cost": float(cost),
                "ttl_secs": _compute_ttl_secs(capacity, refill_rate),
            },
            fetch=True,
        )
        assert row is not None
        return _build_allow_result(row, capacity, refill_rate, cost)

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)

        if float(cost) == 0.0:
            row = await self._execute(
                _PEEK_SQL,
                {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
                fetch=True,
            )
            return _build_peek_result(row, capacity, refill_rate)

        row = await self._execute(
            _CONSUME_SQL,
            _build_consume_params(key, capacity, refill_rate, cost, max_debt),
            fetch=True,
        )
        assert row is not None
        return _build_mutation_result(row[0], capacity, refill_rate)

    async def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")

        if float(amount) == 0.0:
            row = await self._execute(
                _PEEK_SQL,
                {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
                fetch=True,
            )
            return _build_peek_result(row, capacity, refill_rate)

        row = await self._execute(
            _REFUND_SQL,
            {
                "key": key,
                "capacity": float(capacity),
                "refill_rate": float(refill_rate),
                "amount": float(amount),
                "ttl_secs": _compute_ttl_secs(capacity, refill_rate),
            },
            fetch=True,
        )
        if row is None:
            return _build_peek_result(None, capacity, refill_rate)
        return _build_mutation_result(row[0], capacity, refill_rate)
