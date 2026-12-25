"""Backend structural typing protocols for TokenCask."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from tokencask.core.models import RateLimitResult


@runtime_checkable
class SyncBackend(Protocol):
    """Protocol implemented by synchronous rate-limiting storage backends."""

    def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult: ...

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult: ...

    def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult: ...


@runtime_checkable
class AsyncBackend(Protocol):
    """Protocol implemented by asynchronous rate-limiting storage backends."""

    async def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult: ...

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult: ...

    async def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult: ...


@runtime_checkable
class SyncMultiBackend(Protocol):
    """Protocol for synchronous backends supporting atomic multi-key operations."""

    def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]: ...

    def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]: ...

    def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]: ...


@runtime_checkable
class AsyncMultiBackend(Protocol):
    """Protocol for asynchronous backends supporting atomic multi-key operations."""

    async def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]: ...

    async def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]: ...

    async def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]: ...
