"""Tests for client-side blocking `acquire()` on RateLimiter and AsyncRateLimiter."""

from __future__ import annotations

import asyncio
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tokencask import (
    AsyncMemoryBackend,
    AsyncRateLimiter,
    CostExceedsCapacityError,
    MemoryBackend,
    RateLimiter,
    RateLimitError,
    RateLimitResult,
    RateLimitTimeoutError,
)
from tokencask.core import RateLimitTimeoutError as CoreRateLimitTimeoutError


class _FailingSyncBackend:
    def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        raise RuntimeError("backend unavailable")

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        raise RuntimeError("backend unavailable")

    def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        raise RuntimeError("backend unavailable")


class _FailingAsyncBackend:
    async def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        raise RuntimeError("async backend unavailable")

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        raise RuntimeError("async backend unavailable")

    async def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        raise RuntimeError("async backend unavailable")


class _StaticRetrySyncBackend:
    def __init__(self, retry_after: Any, *, allow_after: int | None = None) -> None:
        self.retry_after = retry_after
        self.allow_after = allow_after
        self.calls = 0

    def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.calls += 1
        if self.allow_after is not None and self.calls > self.allow_after:
            return RateLimitResult(
                allowed=True,
                limit=capacity,
                remaining=capacity - cost,
                retry_after=0.0,
                reset_after=0.0,
            )
        return RateLimitResult(
            allowed=False,
            limit=capacity,
            remaining=0.0,
            retry_after=self.retry_after,
            reset_after=0.0,
        )

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        raise NotImplementedError

    def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        raise NotImplementedError


class _StaticRetryAsyncBackend:
    def __init__(self, retry_after: Any) -> None:
        self.retry_after = retry_after
        self.calls = 0

    async def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.calls += 1
        return RateLimitResult(
            allowed=False,
            limit=capacity,
            remaining=0.0,
            retry_after=self.retry_after,
            reset_after=0.0,
        )

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        raise NotImplementedError

    async def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        raise NotImplementedError


def test_sync_acquire_immediate_wait_and_zero_cost() -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=2.0, refill_rate=20.0)

    r1 = limiter.acquire("user:1", cost=2.0, timeout=1.0)
    assert r1.allowed is True
    assert r1.remaining == pytest.approx(0.0, abs=1e-3)

    t_peek = time.monotonic()
    peek = limiter.acquire("user:1", cost=0.0, timeout=0.0)
    assert peek.allowed is True
    assert time.monotonic() - t_peek < 0.05

    t_wait = time.monotonic()
    r2 = limiter.acquire("user:1", cost=1.0, timeout=1.0)
    elapsed = time.monotonic() - t_wait
    assert r2.allowed is True
    assert elapsed >= 0.03


def test_sync_acquire_fail_fast_and_zero_timeout() -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=1.0, refill_rate=0.1)

    assert limiter.acquire("k", cost=1.0, timeout=0.0).allowed is True

    t0 = time.monotonic()
    with pytest.raises(RateLimitTimeoutError) as exc_info:
        limiter.acquire("k", cost=1.0, timeout=0.5)
    assert time.monotonic() - t0 < 0.1
    exc = exc_info.value
    assert isinstance(exc, TimeoutError)
    assert isinstance(exc, RateLimitError)
    assert exc.result is not None
    assert exc.result.allowed is False
    assert exc.result.retry_after > 9.0

    t1 = time.monotonic()
    with pytest.raises(RateLimitTimeoutError):
        limiter.acquire("k", cost=1.0, timeout=0.0)
    assert time.monotonic() - t1 < 0.05


def test_sync_acquire_jitter_clamping_and_multithreaded_waiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=1.0, refill_rate=40.0)

    def worker(_: int) -> RateLimitResult:
        return limiter.acquire("shared", cost=1.0, timeout=2.0, jitter=0.005)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    assert all(r.allowed for r in results)

    # Deterministic check: huge jitter is strictly clamped inside remaining timeout budget.
    sleep_calls: list[float] = []
    real_sleep = time.sleep

    def spy_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        real_sleep(0.05)

    monkeypatch.setattr("tokencask.core.limiter.random.uniform", lambda _a, b: b)
    monkeypatch.setattr("tokencask.core.limiter.time.sleep", spy_sleep)

    tight = RateLimiter(MemoryBackend(), capacity=1.0, refill_rate=50.0)
    assert tight.acquire("tight", cost=1.0, timeout=0.0).allowed is True
    res = tight.acquire("tight", cost=1.0, timeout=0.25, jitter=5.0)
    assert res.allowed is True
    assert len(sleep_calls) == 1
    assert 0.0 < sleep_calls[0] <= 0.25


def test_acquire_validation_and_cost_exceeds_capacity() -> None:
    backend = _StaticRetrySyncBackend(retry_after=0.0)
    limiter = RateLimiter(backend, capacity=5.0, refill_rate=1.0)

    for bad in (-0.1, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            limiter.acquire("k", timeout=bad)
        with pytest.raises(ValueError):
            limiter.acquire("k", jitter=bad)

    for bad_type in (True, False, "1.0"):
        with pytest.raises(TypeError):
            limiter.acquire("k", timeout=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            limiter.acquire("k", jitter=bad_type)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        limiter.acquire("k", jitter=None)  # type: ignore[arg-type]

    assert backend.calls == 0

    mem_limiter = RateLimiter(MemoryBackend(), capacity=5.0, refill_rate=1.0)
    t0 = time.monotonic()
    with pytest.raises(CostExceedsCapacityError):
        mem_limiter.acquire("k", cost=6.0, timeout=5.0)
    assert time.monotonic() - t0 < 0.05


def test_acquire_non_finite_and_negative_retry_after() -> None:
    for bad_retry in (math.nan, math.inf, -math.inf):
        for timeout_val in (None, 0.5):
            limiter = RateLimiter(
                _StaticRetrySyncBackend(retry_after=bad_retry),
                capacity=1.0,
                refill_rate=1.0,
            )
            with pytest.raises(ValueError, match="retry_after"):
                limiter.acquire("k", cost=1.0, timeout=timeout_val)

    none_limiter = RateLimiter(
        _StaticRetrySyncBackend(retry_after=None),
        capacity=1.0,
        refill_rate=1.0,
    )
    with pytest.raises(TypeError, match="retry_after"):
        none_limiter.acquire("k", cost=1.0, timeout=0.5)

    # Finite negative retry_after safely falls back to _MIN_ACQUIRE_SLEEP instead of crashing.
    neg_backend = _StaticRetrySyncBackend(retry_after=-1.0, allow_after=1)
    neg_limiter = RateLimiter(neg_backend, capacity=1.0, refill_rate=1.0)
    res = neg_limiter.acquire("k", cost=1.0, timeout=0.5)
    assert res.allowed is True
    assert neg_backend.calls == 2


def test_acquire_oversized_key_is_hashed_in_timeout_error() -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=1.0, refill_rate=0.1)
    huge_key = "x" * 2000
    assert limiter.acquire(huge_key, cost=1.0, timeout=0.0).allowed is True

    with pytest.raises(RateLimitTimeoutError) as exc_info:
        limiter.acquire(huge_key, cost=1.0, timeout=0.1)
    msg = str(exc_info.value)
    assert "sha256:" in msg
    assert len(msg) < 400


def test_sync_acquire_unbounded_timeout_fallback_and_resilience() -> None:
    default_exc = RateLimitTimeoutError()
    assert default_exc.result is None
    assert CoreRateLimitTimeoutError is RateLimitTimeoutError

    # timeout=None with jitter > 0 waits and succeeds after refill.
    limiter = RateLimiter(MemoryBackend(), capacity=1.0, refill_rate=40.0)
    assert limiter.acquire("u", cost=1.0, timeout=None).allowed is True
    res = limiter.acquire("u", cost=1.0, timeout=None, jitter=0.002)
    assert res.allowed is True

    # Failing primary with fallback backend throttles and succeeds via fallback.
    fb_limiter = RateLimiter(
        _FailingSyncBackend(),
        capacity=1.0,
        refill_rate=40.0,
        fallback=MemoryBackend(),
    )
    assert fb_limiter.acquire("fb", cost=1.0, timeout=0.5).allowed is True
    t0 = time.monotonic()
    assert fb_limiter.acquire("fb", cost=1.0, timeout=0.5).allowed is True
    assert time.monotonic() - t0 >= 0.015

    # fail_open=True / False without fallback.
    open_limiter = RateLimiter(_FailingSyncBackend(), capacity=5.0, refill_rate=1.0, fail_open=True)
    assert open_limiter.acquire("k", cost=1.0, timeout=1.0).allowed is True

    closed_limiter = RateLimiter(
        _FailingSyncBackend(), capacity=5.0, refill_rate=1.0, fail_open=False
    )
    with pytest.raises(RuntimeError, match="backend unavailable"):
        closed_limiter.acquire("k", cost=1.0, timeout=1.0)

    # Zero retry_after must not busy-spin.
    zero_backend = _StaticRetrySyncBackend(retry_after=0.0)
    zero_limiter = RateLimiter(zero_backend, capacity=1.0, refill_rate=1.0)
    t1 = time.monotonic()
    with pytest.raises(RateLimitTimeoutError):
        zero_limiter.acquire("k", cost=1.0, timeout=0.03)
    assert time.monotonic() - t1 < 0.2
    assert zero_backend.calls < 100


@pytest.mark.asyncio
async def test_async_acquire_parity_fallback_and_cancellation() -> None:
    limiter = AsyncRateLimiter(AsyncMemoryBackend(), capacity=1.0, refill_rate=40.0)

    # Validation parity & cost=0.0 peek.
    with pytest.raises(ValueError):
        await limiter.acquire("k", timeout=-1.0)
    with pytest.raises(TypeError):
        await limiter.acquire("k", jitter=True)
    with pytest.raises(CostExceedsCapacityError):
        await limiter.acquire("k", cost=2.0, timeout=1.0)
    assert (await limiter.acquire("k", cost=0.0, timeout=0.0)).allowed is True

    # Concurrent waiters.
    results = await asyncio.gather(
        *[limiter.acquire("async-key", cost=1.0, timeout=2.0, jitter=0.005) for _ in range(4)]
    )
    assert all(r.allowed for r in results)

    # Fallback throttling & fail_open=True/False.
    fb_limiter = AsyncRateLimiter(
        _FailingAsyncBackend(),
        capacity=1.0,
        refill_rate=40.0,
        fallback=AsyncMemoryBackend(),
    )
    assert (await fb_limiter.acquire("afb", cost=1.0, timeout=0.5)).allowed is True
    t_fb = time.monotonic()
    assert (await fb_limiter.acquire("afb", cost=1.0, timeout=0.5)).allowed is True
    assert time.monotonic() - t_fb >= 0.015

    open_limiter = AsyncRateLimiter(
        _FailingAsyncBackend(), capacity=5.0, refill_rate=1.0, fail_open=True
    )
    assert (await open_limiter.acquire("k", cost=1.0, timeout=1.0)).allowed is True

    closed_limiter = AsyncRateLimiter(
        _FailingAsyncBackend(), capacity=5.0, refill_rate=1.0, fail_open=False
    )
    with pytest.raises(RuntimeError, match="async backend unavailable"):
        await closed_limiter.acquire("k", cost=1.0, timeout=1.0)

    # Async zero-retry_after busy-spin cap.
    zero_backend = _StaticRetryAsyncBackend(retry_after=0.0)
    zero_limiter = AsyncRateLimiter(zero_backend, capacity=1.0, refill_rate=1.0)
    with pytest.raises(RateLimitTimeoutError):
        await zero_limiter.acquire("k", cost=1.0, timeout=0.03)
    assert zero_backend.calls < 100

    # timeout=0.0 hit/miss & fail-fast.
    slow = AsyncRateLimiter(AsyncMemoryBackend(), capacity=1.0, refill_rate=0.1)
    assert (await slow.acquire("slow-key", cost=1.0, timeout=0.0)).allowed is True
    with pytest.raises(RateLimitTimeoutError):
        await slow.acquire("slow-key", cost=1.0, timeout=0.0)
    t0 = time.monotonic()
    with pytest.raises(RateLimitTimeoutError) as exc_info:
        await slow.acquire("slow-key", cost=1.0, timeout=0.5)
    assert time.monotonic() - t0 < 0.1
    assert exc_info.value.result is not None
    assert exc_info.value.result.allowed is False

    # Task cancellation exits cleanly while awaiting refill sleep.
    task = asyncio.create_task(slow.acquire("slow-key", cost=1.0, timeout=None))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
