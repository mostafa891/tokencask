"""Distributed PostgreSQL rate limiting backends via single atomic SQL upsert."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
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

_ADVISORY_LOCK_SQL = """
WITH ordered AS MATERIALIZED (
    SELECT DISTINCT hashtextextended(k, 0) AS lock_id
    FROM unnest(%(keys)s::TEXT[]) AS k
    ORDER BY 1
)
SELECT pg_advisory_xact_lock(lock_id) FROM ordered;
"""

_SELECT_MANY_FOR_UPDATE_SQL = """
WITH locked AS MATERIALIZED (
    SELECT key, tokens, last_refill
    FROM rate_limits
    WHERE key = ANY(%(keys)s::TEXT[])
    ORDER BY key
    FOR UPDATE
)
SELECT clock_timestamp() AS now, l.key, l.tokens, l.last_refill
FROM (VALUES (1)) AS _
LEFT JOIN locked l ON TRUE;
"""

_SELECT_MANY_READ_SQL = """
WITH ts AS (SELECT clock_timestamp() AS now)
SELECT ts.now, r.key, r.tokens, r.last_refill
FROM ts
LEFT JOIN rate_limits r ON r.key = ANY(%(keys)s::TEXT[]);
"""

_UPSERT_MANY_SQL = """
INSERT INTO rate_limits (key, tokens, last_refill, expires_at, last_allowed)
SELECT k, t, lr, ea, TRUE
FROM unnest(
    %(keys)s::TEXT[],
    %(tokens)s::DOUBLE PRECISION[],
    %(last_refills)s::TIMESTAMPTZ[],
    %(expires_ats)s::TIMESTAMPTZ[]
) AS v(k, t, lr, ea)
ON CONFLICT (key) DO UPDATE SET
    tokens = EXCLUDED.tokens,
    last_refill = EXCLUDED.last_refill,
    expires_at = EXCLUDED.expires_at,
    last_allowed = TRUE;
"""

_UPDATE_EXISTING_MANY_SQL = """
UPDATE rate_limits AS r
SET
    tokens = v.t,
    last_refill = v.lr,
    expires_at = v.ea,
    last_allowed = TRUE
FROM unnest(
    %(keys)s::TEXT[],
    %(tokens)s::DOUBLE PRECISION[],
    %(last_refills)s::TIMESTAMPTZ[],
    %(expires_ats)s::TIMESTAMPTZ[]
) AS v(k, t, lr, ea)
WHERE r.key = v.k;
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


def _validate_multi_key(key: str, seen: set[str]) -> None:
    _validate_key(key)
    if key in seen:
        raise ValueError("duplicate key in multi-limit operation")
    seen.add(key)


def _parse_locked_rows(
    rows: Sequence[tuple[Any, ...]],
) -> tuple[Any, dict[str, tuple[float, Any]]]:
    now_ts = rows[0][0]
    existing: dict[str, tuple[float, Any]] = {}
    for row in rows:
        row_key = row[1]
        if row_key is not None:
            existing[str(row_key)] = (float(row[2]), row[3])
    return now_ts, existing


def _compute_refilled_pg(
    existing_entry: tuple[float, Any] | None,
    now_ts: Any,
    capacity: float,
    refill_rate: float,
) -> float:
    if existing_entry is None:
        return capacity
    tokens, last_refill = existing_entry
    elapsed = max(0.0, float((now_ts - last_refill).total_seconds()))
    return min(capacity, tokens + elapsed * refill_rate)


def _pack_write_params(writes: list[tuple[str, float, Any, Any]]) -> dict[str, Any] | None:
    if not writes:
        return None
    writes.sort(key=lambda item: item[0])
    return {
        "keys": [w[0] for w in writes],
        "tokens": [w[1] for w in writes],
        "last_refills": [w[2] for w in writes],
        "expires_ats": [w[3] for w in writes],
    }


def _compute_allow_many_plan(
    items: Sequence[tuple[str, float, float, float]],
    now_ts: Any,
    existing: dict[str, tuple[float, Any]],
) -> tuple[list[RateLimitResult], dict[str, Any] | None]:
    currents = [
        _compute_refilled_pg(existing.get(key), now_ts, cap, rate)
        for key, cap, rate, _ in items
    ]
    all_allowed = all(
        cost == 0.0 or cur >= cost for cur, (_, _, _, cost) in zip(currents, items)
    )
    results: list[RateLimitResult] = []
    writes: list[tuple[str, float, Any, Any]] = []

    for (key, cap, rate, cost), cur in zip(items, currents):
        entry = existing.get(key)
        if all_allowed:
            if cost > 0.0:
                remaining = _normalize_zero(cur - cost)
                write_ts = max(now_ts, entry[1]) if entry is not None else now_ts
                expires_at = write_ts + timedelta(seconds=_compute_ttl_secs(cap, rate))
                writes.append((key, remaining, write_ts, expires_at))
                reset_after = max(0.0, (cap - remaining) / rate)
                results.append(RateLimitResult(True, cap, remaining, 0.0, reset_after))
            else:
                norm_cur = _normalize_zero(cur)
                reset_after = max(0.0, (cap - norm_cur) / rate)
                results.append(RateLimitResult(True, cap, norm_cur, 0.0, reset_after))
        else:
            norm_cur = _normalize_zero(cur)
            item_ok = cost == 0.0 or norm_cur >= cost
            retry_after = 0.0 if item_ok else max(0.0, (cost - norm_cur) / rate)
            reset_after = max(0.0, (cap - norm_cur) / rate)
            results.append(RateLimitResult(item_ok, cap, norm_cur, retry_after, reset_after))

    return results, (_pack_write_params(writes) if all_allowed else None)


def _compute_consume_many_plan(
    items: Sequence[tuple[str, float, float, float, float | None]],
    now_ts: Any,
    existing: dict[str, tuple[float, Any]],
) -> tuple[list[RateLimitResult], dict[str, Any] | None]:
    results: list[RateLimitResult] = []
    writes: list[tuple[str, float, Any, Any]] = []

    for key, cap, rate, cost, max_debt in items:
        entry = existing.get(key)
        cur = _compute_refilled_pg(entry, now_ts, cap, rate)
        if cost == 0.0:
            norm_cur = _normalize_zero(cur)
            reset_after = max(0.0, (cap - norm_cur) / rate)
            results.append(RateLimitResult(True, cap, norm_cur, 0.0, reset_after))
            continue

        min_tokens = -max_debt if max_debt is not None else _MIN_FINITE_TOKENS
        if min_tokens == 0.0:
            min_tokens = 0.0
        clamped_min = max(_MIN_FINITE_TOKENS, min_tokens)
        if cur <= clamped_min + cost:
            remaining = clamped_min
        else:
            remaining = max(clamped_min, cur - cost)
        remaining = _normalize_zero(remaining)
        write_ts = max(now_ts, entry[1]) if entry is not None else now_ts
        expires_at = write_ts + timedelta(seconds=_compute_ttl_secs(cap, rate, remaining))
        writes.append((key, remaining, write_ts, expires_at))
        reset_after = max(0.0, (cap - remaining) / rate)
        results.append(RateLimitResult(True, cap, remaining, 0.0, reset_after))

    return results, _pack_write_params(writes)


def _compute_refund_many_plan(
    items: Sequence[tuple[str, float, float, float]],
    now_ts: Any,
    existing: dict[str, tuple[float, Any]],
) -> tuple[list[RateLimitResult], dict[str, Any] | None]:
    results: list[RateLimitResult] = []
    writes: list[tuple[str, float, Any, Any]] = []

    for key, cap, rate, amount in items:
        entry = existing.get(key)
        if entry is None:
            results.append(RateLimitResult(True, cap, cap, 0.0, 0.0))
            continue
        cur = _compute_refilled_pg(entry, now_ts, cap, rate)
        if amount == 0.0:
            norm_cur = _normalize_zero(cur)
            reset_after = max(0.0, (cap - norm_cur) / rate)
            results.append(RateLimitResult(True, cap, norm_cur, 0.0, reset_after))
            continue
        remaining = cap if cur >= (cap - amount) else min(cap, cur + amount)
        remaining = _normalize_zero(remaining)
        write_ts = max(now_ts, entry[1])
        expires_at = write_ts + timedelta(seconds=_compute_ttl_secs(cap, rate, remaining))
        writes.append((key, remaining, write_ts, expires_at))
        reset_after = max(0.0, (cap - remaining) / rate)
        results.append(RateLimitResult(True, cap, remaining, 0.0, reset_after))

    return results, _pack_write_params(writes)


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

        allow_params = {
            "key": key,
            "capacity": float(capacity),
            "refill_rate": float(refill_rate),
            "cost": float(cost),
            "ttl_secs": _compute_ttl_secs(capacity, refill_rate),
        }
        row = None
        for _ in range(3):
            row = self._execute(_ALLOW_SQL, allow_params, fetch=True)
            if row is not None:
                return _build_allow_result(row, capacity, refill_rate, cost)

        peek_row = self._execute(
            _PEEK_SQL,
            {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
            fetch=True,
        )
        remaining = float(peek_row[0]) if peek_row is not None else 0.0
        return _build_allow_result((False, remaining), capacity, refill_rate, cost)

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


    def _run_multi_on_conn(
        self,
        conn: Connection[Any],
        keys: list[str],
        *,
        needs_lock: bool,
        write_sql: QueryNoTemplate,
        plan_fn: Any,
    ) -> list[RateLimitResult]:
        if not needs_lock and conn.autocommit:
            with conn.cursor() as cur:
                cur.execute(_SELECT_MANY_READ_SQL, {"keys": keys})
                rows = cur.fetchall()
            now_ts, existing = _parse_locked_rows(rows)
            results, _ = plan_fn(now_ts, existing)
            return cast("list[RateLimitResult]", results)
        with conn.transaction(), conn.cursor() as cur:
            if needs_lock:
                cur.execute(_ADVISORY_LOCK_SQL, {"keys": keys})
                cur.execute(_SELECT_MANY_FOR_UPDATE_SQL, {"keys": keys})
            else:
                cur.execute(_SELECT_MANY_READ_SQL, {"keys": keys})
            rows = cur.fetchall()
            now_ts, existing = _parse_locked_rows(rows)
            results, write_params = plan_fn(now_ts, existing)
            if write_params is not None:
                cur.execute(write_sql, write_params)
            return cast("list[RateLimitResult]", results)

    def _execute_multi(
        self,
        keys: list[str],
        *,
        needs_lock: bool,
        write_sql: QueryNoTemplate,
        plan_fn: Any,
    ) -> list[RateLimitResult]:
        if self._is_pool:
            pool = cast("ConnectionPool[Any]", self._conn_or_pool)
            with pool.connection() as conn:
                return self._run_multi_on_conn(
                    conn, keys, needs_lock=needs_lock, write_sql=write_sql, plan_fn=plan_fn
                )
        raw_conn = cast("Connection[Any]", self._conn_or_pool)
        return self._run_multi_on_conn(
            raw_conn, keys, needs_lock=needs_lock, write_sql=write_sql, plan_fn=plan_fn
        )

    def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        normalized: list[tuple[str, float, float, float]] = []
        for key, capacity, refill_rate, cost in items:
            _validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, cost, allow_exceed=False)
            normalized.append((key, float(capacity), float(refill_rate), float(cost)))
        keys = [it[0] for it in normalized]
        needs_lock = any(it[3] > 0.0 for it in normalized)
        return self._execute_multi(
            keys,
            needs_lock=needs_lock,
            write_sql=_UPSERT_MANY_SQL,
            plan_fn=lambda now_ts, existing: _compute_allow_many_plan(
                normalized, now_ts, existing
            ),
        )

    def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        normalized: list[tuple[str, float, float, float, float | None]] = []
        for key, capacity, refill_rate, cost, max_debt in items:
            _validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)
            debt = float(max_debt) if max_debt is not None else None
            normalized.append((key, float(capacity), float(refill_rate), float(cost), debt))
        keys = [it[0] for it in normalized]
        needs_lock = any(it[3] > 0.0 for it in normalized)
        return self._execute_multi(
            keys,
            needs_lock=needs_lock,
            write_sql=_UPSERT_MANY_SQL,
            plan_fn=lambda now_ts, existing: _compute_consume_many_plan(
                normalized, now_ts, existing
            ),
        )

    def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        normalized: list[tuple[str, float, float, float]] = []
        for key, capacity, refill_rate, amount in items:
            _validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")
            normalized.append((key, float(capacity), float(refill_rate), float(amount)))
        keys = [it[0] for it in normalized]
        needs_lock = any(it[3] > 0.0 for it in normalized)
        return self._execute_multi(
            keys,
            needs_lock=needs_lock,
            write_sql=_UPDATE_EXISTING_MANY_SQL,
            plan_fn=lambda now_ts, existing: _compute_refund_many_plan(
                normalized, now_ts, existing
            ),
        )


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

        allow_params = {
            "key": key,
            "capacity": float(capacity),
            "refill_rate": float(refill_rate),
            "cost": float(cost),
            "ttl_secs": _compute_ttl_secs(capacity, refill_rate),
        }
        row = None
        for _ in range(3):
            row = await self._execute(_ALLOW_SQL, allow_params, fetch=True)
            if row is not None:
                return _build_allow_result(row, capacity, refill_rate, cost)

        peek_row = await self._execute(
            _PEEK_SQL,
            {"key": key, "capacity": float(capacity), "refill_rate": float(refill_rate)},
            fetch=True,
        )
        remaining = float(peek_row[0]) if peek_row is not None else 0.0
        return _build_allow_result((False, remaining), capacity, refill_rate, cost)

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

    async def _run_multi_on_conn(
        self,
        conn: AsyncConnection[Any],
        keys: list[str],
        *,
        needs_lock: bool,
        write_sql: QueryNoTemplate,
        plan_fn: Any,
    ) -> list[RateLimitResult]:
        if not needs_lock and conn.autocommit:
            async with conn.cursor() as cur:
                await cur.execute(_SELECT_MANY_READ_SQL, {"keys": keys})
                rows = await cur.fetchall()
            now_ts, existing = _parse_locked_rows(rows)
            results, _ = plan_fn(now_ts, existing)
            return cast("list[RateLimitResult]", results)
        async with conn.transaction(), conn.cursor() as cur:
            if needs_lock:
                await cur.execute(_ADVISORY_LOCK_SQL, {"keys": keys})
                await cur.execute(_SELECT_MANY_FOR_UPDATE_SQL, {"keys": keys})
            else:
                await cur.execute(_SELECT_MANY_READ_SQL, {"keys": keys})
            rows = await cur.fetchall()
            now_ts, existing = _parse_locked_rows(rows)
            results, write_params = plan_fn(now_ts, existing)
            if write_params is not None:
                await cur.execute(write_sql, write_params)
            return cast("list[RateLimitResult]", results)

    async def _execute_multi(
        self,
        keys: list[str],
        *,
        needs_lock: bool,
        write_sql: QueryNoTemplate,
        plan_fn: Any,
    ) -> list[RateLimitResult]:
        if self._is_pool:
            pool = cast("AsyncConnectionPool[Any]", self._conn_or_pool)
            async with pool.connection() as conn:
                return await self._run_multi_on_conn(
                    conn, keys, needs_lock=needs_lock, write_sql=write_sql, plan_fn=plan_fn
                )
        raw_conn = cast("AsyncConnection[Any]", self._conn_or_pool)
        return await self._run_multi_on_conn(
            raw_conn, keys, needs_lock=needs_lock, write_sql=write_sql, plan_fn=plan_fn
        )

    async def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        normalized: list[tuple[str, float, float, float]] = []
        for key, capacity, refill_rate, cost in items:
            _validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, cost, allow_exceed=False)
            normalized.append((key, float(capacity), float(refill_rate), float(cost)))
        keys = [it[0] for it in normalized]
        needs_lock = any(it[3] > 0.0 for it in normalized)
        return await self._execute_multi(
            keys,
            needs_lock=needs_lock,
            write_sql=_UPSERT_MANY_SQL,
            plan_fn=lambda now_ts, existing: _compute_allow_many_plan(
                normalized, now_ts, existing
            ),
        )

    async def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        normalized: list[tuple[str, float, float, float, float | None]] = []
        for key, capacity, refill_rate, cost, max_debt in items:
            _validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)
            debt = float(max_debt) if max_debt is not None else None
            normalized.append((key, float(capacity), float(refill_rate), float(cost), debt))
        keys = [it[0] for it in normalized]
        needs_lock = any(it[3] > 0.0 for it in normalized)
        return await self._execute_multi(
            keys,
            needs_lock=needs_lock,
            write_sql=_UPSERT_MANY_SQL,
            plan_fn=lambda now_ts, existing: _compute_consume_many_plan(
                normalized, now_ts, existing
            ),
        )

    async def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        normalized: list[tuple[str, float, float, float]] = []
        for key, capacity, refill_rate, amount in items:
            _validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")
            normalized.append((key, float(capacity), float(refill_rate), float(amount)))
        keys = [it[0] for it in normalized]
        needs_lock = any(it[3] > 0.0 for it in normalized)
        return await self._execute_multi(
            keys,
            needs_lock=needs_lock,
            write_sql=_UPDATE_EXISTING_MANY_SQL,
            plan_fn=lambda now_ts, existing: _compute_refund_many_plan(
                normalized, now_ts, existing
            ),
        )
