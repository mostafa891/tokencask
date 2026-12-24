"""High-level RateLimiter and AsyncRateLimiter with resilience and LLM reconciliation."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from tokencask.core.models import (
    CostExceedsCapacityError,
    RateLimitResult,
    ensure_finite_number,
    normalize_key,
    validate_key_config,
    validate_params,
)
from tokencask.core.protocol import AsyncBackend, SyncBackend

logger = logging.getLogger("tokencask")

_VALIDATION_ERRORS = (ValueError, TypeError, CostExceedsCapacityError)


class _BaseLimiter:
    """Shared configuration, validation, and resilience helpers for limiters."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        *,
        fail_open: bool = True,
        key_prefix: str = "tg:",
        max_key_length: int = 256,
        max_debt: float | None = None,
    ) -> None:
        validate_params(capacity, refill_rate, 0.0, allow_exceed=True, max_debt=max_debt)
        validate_key_config(key_prefix, max_key_length, length_name="max_key_length")

        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.fail_open = fail_open
        self.key_prefix = key_prefix
        self.max_key_length = max_key_length
        self.max_debt = float(max_debt) if max_debt is not None else None
        self._fast_char_limit = max(0, (max_key_length - len(key_prefix.encode("utf-8"))) // 4)

    def _prepare_key(self, key: str) -> str:
        if type(key) is str and key and len(key) <= self._fast_char_limit:
            return self.key_prefix + key
        return normalize_key(self.key_prefix, key, max_length=self.max_key_length)

    def _fail_open_result(self) -> RateLimitResult:
        return RateLimitResult(
            allowed=True,
            limit=self.capacity,
            remaining=self.capacity,
            retry_after=0.0,
            reset_after=0.0,
        )

    @staticmethod
    def _validate_reconcile_amounts(estimated: float, actual: float) -> tuple[float, float]:
        est = ensure_finite_number(estimated, "estimated")
        if est < 0.0:
            raise ValueError("estimated must be >= 0")
        act = ensure_finite_number(actual, "actual")
        if act < 0.0:
            raise ValueError("actual must be >= 0")
        return est, act

    def _handle_sync_error(
        self,
        op_name: str,
        safe_key: str,
        exc: Exception,
        fallback_fn: Callable[[], RateLimitResult] | None,
    ) -> RateLimitResult:
        logger.warning("Rate limiter backend error (%s) for key=%r: %s", op_name, safe_key, exc)
        if fallback_fn is not None:
            try:
                return fallback_fn()
            except _VALIDATION_ERRORS:
                raise
            except Exception as fb_exc:
                logger.warning(
                    "Rate limiter fallback error (%s) for key=%r: %s",
                    op_name,
                    safe_key,
                    fb_exc,
                )
                if self.fail_open:
                    return self._fail_open_result()
                raise exc from fb_exc
        if self.fail_open:
            return self._fail_open_result()
        raise exc

    def _run_sync(
        self,
        op_name: str,
        safe_key: str,
        primary_fn: Callable[[], RateLimitResult],
        fallback_fn: Callable[[], RateLimitResult] | None,
    ) -> RateLimitResult:
        try:
            return primary_fn()
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            return self._handle_sync_error(op_name, safe_key, exc, fallback_fn)

    async def _run_async(
        self,
        op_name: str,
        safe_key: str,
        primary_fn: Callable[[], Awaitable[RateLimitResult]],
        fallback_fn: Callable[[], Awaitable[RateLimitResult]] | None,
    ) -> RateLimitResult:
        try:
            return await primary_fn()
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:
            logger.warning("Rate limiter backend error (%s) for key=%r: %s", op_name, safe_key, exc)
            if fallback_fn is not None:
                try:
                    return await fallback_fn()
                except _VALIDATION_ERRORS:
                    raise
                except Exception as fb_exc:
                    logger.warning(
                        "Rate limiter fallback error (%s) for key=%r: %s",
                        op_name,
                        safe_key,
                        fb_exc,
                    )
                    if self.fail_open:
                        return self._fail_open_result()
                    raise exc from fb_exc
            if self.fail_open:
                return self._fail_open_result()
            raise


class RateLimiter(_BaseLimiter):
    """Synchronous rate limiter with fallback insurance and fail-open resilience."""

    def __init__(
        self,
        backend: SyncBackend,
        capacity: float,
        refill_rate: float,
        *,
        fail_open: bool = True,
        fallback: SyncBackend | None = None,
        key_prefix: str = "tg:",
        max_key_length: int = 256,
        max_debt: float | None = None,
    ) -> None:
        super().__init__(
            capacity,
            refill_rate,
            fail_open=fail_open,
            key_prefix=key_prefix,
            max_key_length=max_key_length,
            max_debt=max_debt,
        )
        self.backend = backend
        self.fallback = fallback

    def allow(self, key: str, cost: float = 1.0) -> RateLimitResult:
        """Checks and consumes `cost` tokens if available."""
        if not ((type(cost) is float or type(cost) is int) and 0.0 <= cost <= self.capacity):
            validate_params(self.capacity, self.refill_rate, cost, allow_exceed=False)
        safe_key = (
            (self.key_prefix + key)
            if (type(key) is str and key and len(key) <= self._fast_char_limit)
            else normalize_key(self.key_prefix, key, max_length=self.max_key_length)
        )
        try:
            return self.backend.allow(safe_key, self.capacity, self.refill_rate, cost)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            fb = self.fallback
            return self._handle_sync_error(
                "allow",
                safe_key,
                exc,
                (lambda: fb.allow(safe_key, self.capacity, self.refill_rate, cost))
                if fb is not None
                else None,
            )

    def consume(self, key: str, cost: float) -> RateLimitResult:
        """Unconditionally deducts `cost` tokens (post-request LLM usage)."""
        validate_params(
            self.capacity,
            self.refill_rate,
            cost,
            allow_exceed=True,
            max_debt=self.max_debt,
        )
        safe_key = self._prepare_key(key)
        fb = self.fallback
        return self._run_sync(
            "consume",
            safe_key,
            lambda: self.backend.consume(
                safe_key, self.capacity, self.refill_rate, cost, max_debt=self.max_debt
            ),
            (
                lambda: fb.consume(
                    safe_key, self.capacity, self.refill_rate, cost, max_debt=self.max_debt
                )
            )
            if fb is not None
            else None,
        )

    def refund(self, key: str, amount: float) -> RateLimitResult:
        """Refunds `amount` tokens back into the bucket, capped at `capacity`."""
        validate_params(
            self.capacity,
            self.refill_rate,
            amount,
            allow_exceed=True,
            cost_name="amount",
        )
        safe_key = self._prepare_key(key)
        fb = self.fallback
        return self._run_sync(
            "refund",
            safe_key,
            lambda: self.backend.refund(safe_key, self.capacity, self.refill_rate, amount),
            (lambda: fb.refund(safe_key, self.capacity, self.refill_rate, amount)) if fb is not None else None,
        )

    def reconcile(self, key: str, estimated: float, actual: float) -> RateLimitResult:
        """Reconciles a prior reservation (`estimated`) against `actual` LLM token usage."""
        est, act = self._validate_reconcile_amounts(estimated, actual)
        if act < est:
            return self.refund(key, est - act)
        if act > est:
            return self.consume(key, act - est)
        return self.allow(key, cost=0.0)


class AsyncRateLimiter(_BaseLimiter):
    """Asynchronous rate limiter with fallback insurance and fail-open resilience."""

    def __init__(
        self,
        backend: AsyncBackend,
        capacity: float,
        refill_rate: float,
        *,
        fail_open: bool = True,
        fallback: AsyncBackend | None = None,
        key_prefix: str = "tg:",
        max_key_length: int = 256,
        max_debt: float | None = None,
    ) -> None:
        super().__init__(
            capacity,
            refill_rate,
            fail_open=fail_open,
            key_prefix=key_prefix,
            max_key_length=max_key_length,
            max_debt=max_debt,
        )
        self.backend = backend
        self.fallback = fallback

    async def allow(self, key: str, cost: float = 1.0) -> RateLimitResult:
        """Asynchronously checks and consumes `cost` tokens if available."""
        validate_params(self.capacity, self.refill_rate, cost, allow_exceed=False)
        safe_key = self._prepare_key(key)
        fb = self.fallback
        return await self._run_async(
            "allow",
            safe_key,
            lambda: self.backend.allow(safe_key, self.capacity, self.refill_rate, cost),
            (lambda: fb.allow(safe_key, self.capacity, self.refill_rate, cost)) if fb is not None else None,
        )

    async def consume(self, key: str, cost: float) -> RateLimitResult:
        """Asynchronously deducts `cost` tokens unconditionally (post-request LLM usage)."""
        validate_params(
            self.capacity,
            self.refill_rate,
            cost,
            allow_exceed=True,
            max_debt=self.max_debt,
        )
        safe_key = self._prepare_key(key)
        fb = self.fallback
        return await self._run_async(
            "consume",
            safe_key,
            lambda: self.backend.consume(
                safe_key, self.capacity, self.refill_rate, cost, max_debt=self.max_debt
            ),
            (
                lambda: fb.consume(
                    safe_key, self.capacity, self.refill_rate, cost, max_debt=self.max_debt
                )
            )
            if fb is not None
            else None,
        )

    async def refund(self, key: str, amount: float) -> RateLimitResult:
        """Asynchronously refunds `amount` tokens back into the bucket, capped at `capacity`."""
        validate_params(
            self.capacity,
            self.refill_rate,
            amount,
            allow_exceed=True,
            cost_name="amount",
        )
        safe_key = self._prepare_key(key)
        fb = self.fallback
        return await self._run_async(
            "refund",
            safe_key,
            lambda: self.backend.refund(safe_key, self.capacity, self.refill_rate, amount),
            (lambda: fb.refund(safe_key, self.capacity, self.refill_rate, amount)) if fb is not None else None,
        )

    async def reconcile(self, key: str, estimated: float, actual: float) -> RateLimitResult:
        """Asynchronously reconciles `estimated` against `actual` LLM token usage."""
        est, act = self._validate_reconcile_amounts(estimated, actual)
        if act < est:
            return await self.refund(key, est - act)
        if act > est:
            return await self.consume(key, act - est)
        return await self.allow(key, cost=0.0)
