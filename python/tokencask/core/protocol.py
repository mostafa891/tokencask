"""Backend structural typing protocols for TokenCask."""

from __future__ import annotations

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
