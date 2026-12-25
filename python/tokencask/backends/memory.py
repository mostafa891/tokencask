"""In-memory rate limiting backends powered by the Rust engine."""

from __future__ import annotations

import math
from collections.abc import Sequence

from tokencask._tokencask import RustMemoryEngine
from tokencask.core.models import RateLimitResult, validate_params

_INF = math.inf


class _BaseMemoryBackend:
    """Shared Rust engine wrapper for sync and async in-memory backends."""

    def __init__(self, max_keys: int = 100_000) -> None:
        if isinstance(max_keys, bool) or not isinstance(max_keys, int) or max_keys <= 0:
            raise ValueError("max_keys must be > 0")
        self._engine = RustMemoryEngine(max_keys=max_keys)

    def _allow_impl(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        if not (
            type(capacity) is float
            and type(refill_rate) is float
            and (type(cost) is float or type(cost) is int)
            and 0.0 < capacity < _INF
            and 0.0 < refill_rate < _INF
            and 0.0 <= cost <= capacity
        ):
            validate_params(capacity, refill_rate, cost, allow_exceed=False)
        allowed, remaining, retry_after, reset_after = self._engine.check_and_consume(
            key, float(capacity), float(refill_rate), float(cost)
        )
        return RateLimitResult(
            allowed=allowed,
            limit=float(capacity),
            remaining=remaining,
            retry_after=retry_after,
            reset_after=reset_after,
        )

    def _consume_impl(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        validate_params(
            capacity,
            refill_rate,
            cost,
            allow_exceed=True,
            max_debt=max_debt,
        )
        debt_arg = float(max_debt) if max_debt is not None else None
        allowed, remaining, retry_after, reset_after = self._engine.force_consume(
            key, float(capacity), float(refill_rate), float(cost), max_debt=debt_arg
        )
        return RateLimitResult(
            allowed=allowed,
            limit=float(capacity),
            remaining=remaining,
            retry_after=retry_after,
            reset_after=reset_after,
        )

    def _refund_impl(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        validate_params(
            capacity,
            refill_rate,
            amount,
            allow_exceed=True,
            cost_name="amount",
        )
        allowed, remaining, retry_after, reset_after = self._engine.refund(
            key, float(capacity), float(refill_rate), float(amount)
        )
        return RateLimitResult(
            allowed=allowed,
            limit=float(capacity),
            remaining=remaining,
            retry_after=retry_after,
            reset_after=reset_after,
        )

    def _validate_multi_key(self, key: str, seen: set[str]) -> None:
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        if not key:
            raise ValueError("key must not be empty")
        if key in seen:
            raise ValueError("duplicate key in multi-limit operation")
        seen.add(key)

    def _allow_many_impl(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        if len(items) == 2 and type(items[0]) is tuple and type(items[1]) is tuple:
            k0, c0, r0, cost0 = items[0]
            k1, c1, r1, cost1 = items[1]
            if (
                type(k0) is str
                and type(k1) is str
                and k0
                and k1
                and k0 != k1
                and type(c0) is float
                and type(r0) is float
                and type(c1) is float
                and type(r1) is float
                and 0.0 < c0 < _INF
                and 0.0 < r0 < _INF
                and 0.0 < c1 < _INF
                and 0.0 < r1 < _INF
                and (type(cost0) is float or type(cost0) is int)
                and (type(cost1) is float or type(cost1) is int)
                and 0.0 <= cost0 <= c0
                and 0.0 <= cost1 <= c1
            ):
                raw = self._engine.check_and_consume_multi(items)
                a0, rem0, ret0, res0 = raw[0]
                a1, rem1, ret1, res1 = raw[1]
                return [
                    RateLimitResult(a0, c0, rem0, ret0, res0),
                    RateLimitResult(a1, c1, rem1, ret1, res1),
                ]
        seen: set[str] = set()
        payload: list[tuple[str, float, float, float]] = []
        for key, capacity, refill_rate, cost in items:
            self._validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, cost, allow_exceed=False)
            payload.append((key, float(capacity), float(refill_rate), float(cost)))
        raw = self._engine.check_and_consume_multi(payload)
        return [
            RateLimitResult(
                allowed=allowed,
                limit=payload[idx][1],
                remaining=remaining,
                retry_after=retry_after,
                reset_after=reset_after,
            )
            for idx, (allowed, remaining, retry_after, reset_after) in enumerate(raw)
        ]

    def _consume_many_impl(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        payload: list[tuple[str, float, float, float, float | None]] = []
        for key, capacity, refill_rate, cost, max_debt in items:
            self._validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)
            debt_arg = float(max_debt) if max_debt is not None else None
            payload.append((key, float(capacity), float(refill_rate), float(cost), debt_arg))
        raw = self._engine.force_consume_multi(payload)
        return [
            RateLimitResult(
                allowed=allowed,
                limit=payload[idx][1],
                remaining=remaining,
                retry_after=retry_after,
                reset_after=reset_after,
            )
            for idx, (allowed, remaining, retry_after, reset_after) in enumerate(raw)
        ]

    def _refund_many_impl(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        seen: set[str] = set()
        payload: list[tuple[str, float, float, float]] = []
        for key, capacity, refill_rate, amount in items:
            self._validate_multi_key(key, seen)
            validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")
            payload.append((key, float(capacity), float(refill_rate), float(amount)))
        raw = self._engine.refund_multi(payload)
        return [
            RateLimitResult(
                allowed=allowed,
                limit=payload[idx][1],
                remaining=remaining,
                retry_after=retry_after,
                reset_after=reset_after,
            )
            for idx, (allowed, remaining, retry_after, reset_after) in enumerate(raw)
        ]

    def len(self) -> int:
        """Returns the number of keys currently stored in the Rust cache."""
        return self._engine.len()

    def __len__(self) -> int:
        return self._engine.len()

    def clear(self) -> None:
        """Removes all keys from the Rust cache."""
        self._engine.clear()


class MemoryBackend(_BaseMemoryBackend):
    """Synchronous bounded in-memory backend backed by Rust."""

    def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        return self._allow_impl(key, capacity, refill_rate, cost)

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return self._consume_impl(key, capacity, refill_rate, cost, max_debt=max_debt)

    def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        return self._refund_impl(key, capacity, refill_rate, amount)

    def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        return self._allow_many_impl(items)

    def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        return self._consume_many_impl(items)

    def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        return self._refund_many_impl(items)


class AsyncMemoryBackend(_BaseMemoryBackend):
    """Asynchronous bounded in-memory backend delegating to the non-blocking Rust engine."""

    async def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        return self._allow_impl(key, capacity, refill_rate, cost)

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return self._consume_impl(key, capacity, refill_rate, cost, max_debt=max_debt)

    async def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        return self._refund_impl(key, capacity, refill_rate, amount)

    async def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        return self._allow_many_impl(items)

    async def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        return self._consume_many_impl(items)

    async def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        return self._refund_many_impl(items)
