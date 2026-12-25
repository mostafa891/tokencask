"""High-level RateLimiter and AsyncRateLimiter with resilience and LLM reconciliation."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable

from tokencask._tokencask import RustRejectionCache
from tokencask.core.models import (
    CostExceedsCapacityError,
    RateLimitResult,
    RateLimitTimeoutError,
    ensure_finite_number,
    normalize_key,
    validate_key_config,
    validate_params,
)
from tokencask.core.protocol import AsyncBackend, SyncBackend

logger = logging.getLogger("tokencask")

_VALIDATION_ERRORS = (ValueError, TypeError, CostExceedsCapacityError)
_MIN_ACQUIRE_SLEEP = 0.001
_MAX_REJECTION_TTL = 86_400.0


def _is_finite_real(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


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
        rejection_cache: bool = False,
        rejection_cache_max_keys: int = 10_000,
        rejection_cache_max_ttl: float = 5.0,
    ) -> None:
        validate_params(capacity, refill_rate, 0.0, allow_exceed=True, max_debt=max_debt)
        validate_key_config(key_prefix, max_key_length, length_name="max_key_length")
        if not isinstance(rejection_cache, bool):
            raise TypeError("rejection_cache must be a bool")
        if isinstance(rejection_cache_max_keys, bool) or not isinstance(
            rejection_cache_max_keys, int
        ):
            raise TypeError("rejection_cache_max_keys must be an int")
        if rejection_cache_max_keys <= 0:
            raise ValueError("rejection_cache_max_keys must be > 0")
        ttl_val = ensure_finite_number(rejection_cache_max_ttl, "rejection_cache_max_ttl")
        if ttl_val <= 0.0 or ttl_val > _MAX_REJECTION_TTL:
            raise ValueError("rejection_cache_max_ttl must be in (0, 86400]")

        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.fail_open = fail_open
        self.key_prefix = key_prefix
        self.max_key_length = max_key_length
        self.max_debt = float(max_debt) if max_debt is not None else None
        self._fast_char_limit = max(0, (max_key_length - len(key_prefix.encode("utf-8"))) // 4)
        self._rejection_cache: RustRejectionCache | None = (
            RustRejectionCache(rejection_cache_max_keys, ttl_val) if rejection_cache else None
        )

    def clear_rejection_cache(self) -> None:
        """Clears all locally cached rejections (no-op when rejection cache is disabled)."""
        if self._rejection_cache is not None:
            self._rejection_cache.clear()

    def _check_rejection_cache(self, safe_key: str, cost: float) -> RateLimitResult | None:
        if self._rejection_cache is None or cost == 0.0:
            return None
        hit = self._rejection_cache.check(safe_key, float(cost))
        if hit is None:
            return None
        return RateLimitResult(
            allowed=False,
            limit=self.capacity,
            remaining=hit[0],
            retry_after=hit[1],
            reset_after=hit[2],
        )

    def _record_rejection(
        self,
        safe_key: str,
        cost: float,
        res: RateLimitResult,
        *,
        expected_epoch: int | None = None,
        elapsed_rtt: float = 0.0,
    ) -> None:
        if self._rejection_cache is None or res.allowed or cost <= 0.0:
            return
        if not (
            _is_finite_real(res.retry_after)
            and res.retry_after > 0.0
            and _is_finite_real(res.remaining)
            and _is_finite_real(res.reset_after)
        ):
            return
        rtt = max(0.0, elapsed_rtt)
        effective_retry = float(res.retry_after) - rtt
        if effective_retry <= 0.0:
            return
        self._rejection_cache.record(
            safe_key,
            float(cost),
            self.capacity,
            float(res.remaining),
            self.refill_rate,
            effective_retry,
            max(0.0, float(res.reset_after) - rtt),
            expected_epoch=expected_epoch,
        )

    def _invalidate_rejection(self, safe_key: str) -> None:
        if self._rejection_cache is not None:
            self._rejection_cache.invalidate(safe_key)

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

    @staticmethod
    def _validate_acquire_params(timeout: float | None, jitter: float) -> tuple[float | None, float]:
        timeout_val: float | None = None
        if timeout is not None:
            timeout_val = ensure_finite_number(timeout, "timeout")
            if timeout_val < 0.0:
                raise ValueError("timeout must be >= 0")
        jitter_val = ensure_finite_number(jitter, "jitter")
        if jitter_val < 0.0:
            raise ValueError("jitter must be >= 0")
        return timeout_val, jitter_val

    def _compute_acquire_sleep(
        self,
        key: str,
        cost: float,
        res: RateLimitResult,
        deadline: float | None,
        jitter: float,
    ) -> float:
        retry_after = ensure_finite_number(res.retry_after, "retry_after")
        wait_s = max(0.0, retry_after)
        if deadline is not None:
            remaining_budget = deadline - time.monotonic()
            if remaining_budget <= 0.0 or wait_s > remaining_budget:
                safe_key = self._prepare_key(key)
                raise RateLimitTimeoutError(
                    f"Cannot acquire {cost} token(s) for key {safe_key!r} within timeout "
                    f"(retry_after={wait_s:.3f}s)",
                    result=res,
                )
            base_sleep = wait_s if wait_s > 0.0 else min(_MIN_ACQUIRE_SLEEP, remaining_budget)
            max_jitter = min(jitter, max(0.0, remaining_budget - base_sleep))
            return base_sleep + (random.uniform(0.0, max_jitter) if max_jitter > 0.0 else 0.0)
        base_sleep = wait_s if wait_s > 0.0 else _MIN_ACQUIRE_SLEEP
        return base_sleep + (random.uniform(0.0, jitter) if jitter > 0.0 else 0.0)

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

    async def _handle_async_error(
        self,
        op_name: str,
        safe_key: str,
        exc: Exception,
        fallback_fn: Callable[[], Awaitable[RateLimitResult]] | None,
    ) -> RateLimitResult:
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
        raise exc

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
        except Exception as exc:  # noqa: BLE001
            return await self._handle_async_error(op_name, safe_key, exc, fallback_fn)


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
        rejection_cache: bool = False,
        rejection_cache_max_keys: int = 10_000,
        rejection_cache_max_ttl: float = 5.0,
    ) -> None:
        super().__init__(
            capacity,
            refill_rate,
            fail_open=fail_open,
            key_prefix=key_prefix,
            max_key_length=max_key_length,
            max_debt=max_debt,
            rejection_cache=rejection_cache,
            rejection_cache_max_keys=rejection_cache_max_keys,
            rejection_cache_max_ttl=rejection_cache_max_ttl,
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
        epoch: int | None = None
        t0 = 0.0
        if self._rejection_cache is not None:
            cached = self._check_rejection_cache(safe_key, cost)
            if cached is not None:
                return cached
            epoch = self._rejection_cache.epoch()
            t0 = time.monotonic()
        try:
            res = self.backend.allow(safe_key, self.capacity, self.refill_rate, cost)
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
        if self._rejection_cache is not None and not res.allowed:
            self._record_rejection(
                safe_key,
                cost,
                res,
                expected_epoch=epoch,
                elapsed_rtt=time.monotonic() - t0,
            )
        return res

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
        try:
            return self._run_sync(
                "refund",
                safe_key,
                lambda: self.backend.refund(safe_key, self.capacity, self.refill_rate, amount),
                (lambda: fb.refund(safe_key, self.capacity, self.refill_rate, amount))
                if fb is not None
                else None,
            )
        finally:
            if self._rejection_cache is not None and amount > 0.0:
                self._invalidate_rejection(safe_key)

    def acquire(
        self,
        key: str,
        cost: float = 1.0,
        *,
        timeout: float | None = None,
        jitter: float = 0.0,
    ) -> RateLimitResult:
        """Blocks until `cost` tokens are acquired or `timeout` elapses."""
        timeout_val, jitter_val = self._validate_acquire_params(timeout, jitter)
        deadline = (time.monotonic() + timeout_val) if timeout_val is not None else None
        while True:
            res = self.allow(key, cost=cost)
            if res.allowed:
                return res
            sleep_for = self._compute_acquire_sleep(key, cost, res, deadline, jitter_val)
            time.sleep(sleep_for)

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
        rejection_cache: bool = False,
        rejection_cache_max_keys: int = 10_000,
        rejection_cache_max_ttl: float = 5.0,
    ) -> None:
        super().__init__(
            capacity,
            refill_rate,
            fail_open=fail_open,
            key_prefix=key_prefix,
            max_key_length=max_key_length,
            max_debt=max_debt,
            rejection_cache=rejection_cache,
            rejection_cache_max_keys=rejection_cache_max_keys,
            rejection_cache_max_ttl=rejection_cache_max_ttl,
        )
        self.backend = backend
        self.fallback = fallback

    async def allow(self, key: str, cost: float = 1.0) -> RateLimitResult:
        """Asynchronously checks and consumes `cost` tokens if available."""
        validate_params(self.capacity, self.refill_rate, cost, allow_exceed=False)
        safe_key = self._prepare_key(key)
        epoch: int | None = None
        t0 = 0.0
        if self._rejection_cache is not None:
            cached = self._check_rejection_cache(safe_key, cost)
            if cached is not None:
                return cached
            epoch = self._rejection_cache.epoch()
            t0 = time.monotonic()
        try:
            res = await self.backend.allow(safe_key, self.capacity, self.refill_rate, cost)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            fb = self.fallback
            return await self._handle_async_error(
                "allow",
                safe_key,
                exc,
                (lambda: fb.allow(safe_key, self.capacity, self.refill_rate, cost))
                if fb is not None
                else None,
            )
        if self._rejection_cache is not None and not res.allowed:
            self._record_rejection(
                safe_key,
                cost,
                res,
                expected_epoch=epoch,
                elapsed_rtt=time.monotonic() - t0,
            )
        return res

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
        try:
            return await self._run_async(
                "refund",
                safe_key,
                lambda: self.backend.refund(safe_key, self.capacity, self.refill_rate, amount),
                (lambda: fb.refund(safe_key, self.capacity, self.refill_rate, amount))
                if fb is not None
                else None,
            )
        finally:
            if self._rejection_cache is not None and amount > 0.0:
                self._invalidate_rejection(safe_key)

    async def acquire(
        self,
        key: str,
        cost: float = 1.0,
        *,
        timeout: float | None = None,
        jitter: float = 0.0,
    ) -> RateLimitResult:
        """Asynchronously waits until `cost` tokens are acquired or `timeout` elapses."""
        timeout_val, jitter_val = self._validate_acquire_params(timeout, jitter)
        deadline = (time.monotonic() + timeout_val) if timeout_val is not None else None
        while True:
            res = await self.allow(key, cost=cost)
            if res.allowed:
                return res
            sleep_for = self._compute_acquire_sleep(key, cost, res, deadline, jitter_val)
            await asyncio.sleep(sleep_for)

    async def reconcile(self, key: str, estimated: float, actual: float) -> RateLimitResult:
        """Asynchronously reconciles `estimated` against `actual` LLM token usage."""
        est, act = self._validate_reconcile_amounts(estimated, actual)
        if act < est:
            return await self.refund(key, est - act)
        if act > est:
            return await self.consume(key, act - est)
        return await self.allow(key, cost=0.0)
