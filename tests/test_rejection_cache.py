"""Tests for RustRejectionCache and RateLimiter/AsyncRateLimiter negative caching."""

from __future__ import annotations

import asyncio
import math
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import pytest

from tokencask import (
    AsyncMemoryBackend,
    AsyncRateLimiter,
    CostExceedsCapacityError,
    MemoryBackend,
    RateLimiter,
    RateLimitResult,
    RustRejectionCache,
)


class _CountingSyncSpy:
    def __init__(self, inner: MemoryBackend) -> None:
        self._inner = inner
        self.allow_calls = 0
        self.refund_calls = 0

    def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.allow_calls += 1
        return self._inner.allow(key, capacity, refill_rate, cost)

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return self._inner.consume(key, capacity, refill_rate, cost, max_debt=max_debt)

    def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        self.refund_calls += 1
        return self._inner.refund(key, capacity, refill_rate, amount)


class _CountingAsyncSpy:
    def __init__(self, inner: AsyncMemoryBackend) -> None:
        self._inner = inner
        self.allow_calls = 0
        self.refund_calls = 0

    async def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.allow_calls += 1
        return await self._inner.allow(key, capacity, refill_rate, cost)

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return await self._inner.consume(key, capacity, refill_rate, cost, max_debt=max_debt)

    async def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        self.refund_calls += 1
        return await self._inner.refund(key, capacity, refill_rate, amount)


class _FlakySyncPrimary:
    def __init__(self, inner: MemoryBackend) -> None:
        self._inner = inner
        self.fail = False
        self.allow_calls = 0

    def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.allow_calls += 1
        if self.fail:
            raise RuntimeError("transient primary failure")
        return self._inner.allow(key, capacity, refill_rate, cost)

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return self._inner.consume(key, capacity, refill_rate, cost, max_debt=max_debt)

    def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        if self.fail:
            raise RuntimeError("transient refund failure")
        return self._inner.refund(key, capacity, refill_rate, amount)


class _FlakyAsyncPrimary:
    def __init__(self, inner: AsyncMemoryBackend) -> None:
        self._inner = inner
        self.fail = False
        self.allow_calls = 0

    async def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.allow_calls += 1
        if self.fail:
            raise RuntimeError("transient async primary failure")
        return await self._inner.allow(key, capacity, refill_rate, cost)

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return await self._inner.consume(key, capacity, refill_rate, cost, max_debt=max_debt)

    async def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        if self.fail:
            raise RuntimeError("transient async refund failure")
        return await self._inner.refund(key, capacity, refill_rate, amount)


class _BuggyRejectBackend:
    def __init__(self, retry_after: Any, remaining: Any = 0.0, reset_after: Any = 1.0) -> None:
        self._retry_after = retry_after
        self._remaining = remaining
        self._reset_after = reset_after
        self.calls = 0

    def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.calls += 1
        return RateLimitResult(
            allowed=False,
            limit=capacity,
            remaining=self._remaining,
            retry_after=self._retry_after,
            reset_after=self._reset_after,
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


class _GatedAsyncBackend:
    def __init__(self, entered: asyncio.Event, release: asyncio.Event) -> None:
        self._entered = entered
        self._release = release
        self._inner = AsyncMemoryBackend()
        self.allow_calls = 0
        self._gate_armed = True

    async def allow(
        self, key: str, capacity: float, refill_rate: float, cost: float = 1.0
    ) -> RateLimitResult:
        self.allow_calls += 1
        if self._gate_armed:
            self._gate_armed = False
            self._entered.set()
            await self._release.wait()
            return RateLimitResult(
                allowed=False,
                limit=capacity,
                remaining=0.0,
                retry_after=5.0,
                reset_after=5.0,
            )
        return await self._inner.allow(key, capacity, refill_rate, cost)

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        return await self._inner.consume(key, capacity, refill_rate, cost, max_debt=max_debt)

    async def refund(
        self, key: str, capacity: float, refill_rate: float, amount: float
    ) -> RateLimitResult:
        return await self._inner.refund(key, capacity, refill_rate, amount)


def test_rust_rejection_cache_cost_awareness_countdown_expiry_and_edge_cases() -> None:
    cache = RustRejectionCache(max_keys=4, max_ttl=0.08)

    with pytest.raises(ValueError):
        RustRejectionCache(max_keys=0)
    for bad_ttl in (0.0, -1.0, math.nan, math.inf, 86_401.0):
        with pytest.raises(ValueError):
            RustRejectionCache(max_keys=10, max_ttl=bad_ttl)

    # Reject empty key and invalid inputs.
    with pytest.raises(ValueError):
        cache.check("", 1.0)
    with pytest.raises(ValueError):
        cache.check("k", -1.0)
    with pytest.raises(ValueError):
        cache.invalidate("")
    with pytest.raises(ValueError):
        cache.record("k", 1.0, 10.0, math.nan, 1.0, 1.0, 1.0)

    # Sub-nanosecond TTL does not insert a dead entry.
    assert cache.record("subns", 1.0, 10.0, 0.0, 1.0, 1e-12, 1.0) is False
    assert cache.len() == 0

    # Zero cost / zero retry_after are ignored.
    assert cache.record("u:0", 0.0, 10.0, 0.0, 1.0, 1.0, 1.0) is False
    assert cache.record("u:0", 1.0, 10.0, 0.0, 1.0, 0.0, 1.0) is False

    # Record a rejection with negative debt balance.
    assert (
        cache.record(
            "u:1",
            cost=5.0,
            limit=10.0,
            remaining=-2.0,
            refill_rate=2.0,
            retry_after=3.5,
            reset_after=6.0,
        )
        is True
    )
    assert cache.len() == 1

    # Lower cost and cost=0.0 bypass the rejection cache.
    assert cache.check("u:1", cost=0.0) is None
    assert cache.check("u:1", cost=4.9) is None

    # Exact cost hits with countdown and negative remaining preserved.
    hit_eq = cache.check("u:1", cost=5.0)
    assert hit_eq is not None
    assert hit_eq[0] < 0.0
    assert 3.0 < hit_eq[1] <= 3.5

    # Higher cost hits with longer retry_after; overflow safely returns None.
    hit_hi = cache.check("u:1", cost=7.0)
    assert hit_hi is not None
    assert hit_hi[1] > hit_eq[1] + 0.9

    overflow_cache = RustRejectionCache(max_keys=4, max_ttl=5.0)
    assert overflow_cache.record("ov", 1.0, 1e308, -0.0, 1e-308, 1.0, 5.0) is True
    assert overflow_cache.check("ov", cost=1e308) is None

    # -0.0 normalization and remaining > limit clamping.
    norm_cache = RustRejectionCache(max_keys=4, max_ttl=5.0)
    assert norm_cache.record("nz", 1.0, 10.0, -0.0, 1.0, 2.0, 5.0) is True
    nz_hit = norm_cache.check("nz", cost=1.0)
    assert nz_hit is not None
    assert nz_hit[0] >= 0.0
    assert norm_cache.record("cl", 1.0, 10.0, 99.0, 1.0, 2.0, 5.0) is True
    cl_hit = norm_cache.check("cl", cost=1.0)
    assert cl_hit is not None
    assert cl_hit[0] <= 10.0

    # Wait past max_ttl -> entry expires and is lazily evicted on check().
    time.sleep(0.1)
    assert cache.check("u:1", cost=5.0) is None
    assert cache.len() == 0

    # Epoch bumps on invalidate() and clear(), stale expected_epoch is rejected.
    epoch_before = cache.epoch()
    assert cache.record("ep", 1.0, 10.0, 0.0, 1.0, 1.0, 1.0, expected_epoch=epoch_before) is True
    assert cache.invalidate("ep") is True
    assert cache.epoch() == epoch_before + 1
    assert cache.record("ep", 1.0, 10.0, 0.0, 1.0, 1.0, 1.0, expected_epoch=epoch_before) is False
    assert cache.check("ep", 1.0) is None
    assert cache.invalidate("ep") is False

    for idx in range(20):
        cache.record(f"evict:{idx}", 1.0, 10.0, 0.0, 1.0, 1.0, 1.0)
    assert cache.len() <= 4
    epoch_pre_clear = cache.epoch()
    cache.clear()
    assert cache.len() == 0
    assert cache.epoch() == epoch_pre_clear + 1


def test_sync_limiter_flood_short_circuit_cost_bypass_and_refund_invalidation() -> None:
    spy = _CountingSyncSpy(MemoryBackend())
    limiter = RateLimiter(
        spy,
        capacity=10.0,
        refill_rate=0.5,
        rejection_cache=True,
        rejection_cache_max_keys=100,
        rejection_cache_max_ttl=5.0,
    )

    assert limiter.allow("user:1", cost=7.0).allowed is True
    assert spy.allow_calls == 1

    first_reject = limiter.allow("user:1", cost=5.0)
    assert first_reject.allowed is False
    assert spy.allow_calls == 2

    # Flood of 50 calls at same/higher cost must NOT touch the backend.
    for _ in range(50):
        blocked = limiter.allow("user:1", cost=5.0)
        assert blocked.allowed is False
        assert blocked.retry_after > 0.0
    assert limiter.allow("user:1", cost=8.0).allowed is False
    assert spy.allow_calls == 2

    # Smaller cost and peek bypass the cache.
    assert limiter.allow("user:1", cost=0.0).allowed is True
    assert spy.allow_calls == 3
    assert limiter.allow("user:1", cost=1.0).allowed is True
    assert spy.allow_calls == 4

    # refund() invalidates cached rejection immediately.
    limiter.refund("user:1", amount=10.0)
    assert limiter.allow("user:1", cost=5.0).allowed is True
    assert spy.allow_calls == 5

    # reconcile(actual < estimated) also invalidates.
    assert limiter.allow("user:1", cost=5.0).allowed is True
    assert limiter.allow("user:1", cost=5.0).allowed is False
    calls_before_reconcile = spy.allow_calls
    limiter.reconcile("user:1", estimated=10.0, actual=0.0)
    assert limiter.allow("user:1", cost=5.0).allowed is True
    assert spy.allow_calls == calls_before_reconcile + 1

    # clear_rejection_cache() forces backend lookup.
    assert limiter.allow("user:1", cost=5.0).allowed is True
    assert limiter.allow("user:1", cost=5.0).allowed is False
    calls_before_clear = spy.allow_calls
    limiter.clear_rejection_cache()
    assert limiter.allow("user:1", cost=5.0).allowed is False
    assert spy.allow_calls == calls_before_clear + 1


def test_fallback_rejection_not_cached_and_refund_error_invalidates() -> None:
    # Sync: fallback rejection must NOT poison cache once primary recovers.
    primary = _FlakySyncPrimary(MemoryBackend())
    fallback = MemoryBackend()
    limiter = RateLimiter(
        primary,
        capacity=1.0,
        refill_rate=0.1,
        fallback=fallback,
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    primary.fail = True
    assert limiter.allow("u1", cost=1.0).allowed is True  # exhausts fallback
    assert limiter.allow("u1", cost=1.0).allowed is False  # rejected by fallback
    primary.fail = False
    # Primary is untouched and full -> must hit primary immediately and succeed!
    assert limiter.allow("u1", cost=1.0).allowed is True

    # Sync: ambiguous refund() error with fail_open=False still invalidates cache.
    closed_primary = _FlakySyncPrimary(MemoryBackend())
    closed_limiter = RateLimiter(
        closed_primary,
        capacity=1.0,
        refill_rate=0.1,
        fail_open=False,
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    assert closed_limiter.allow("u2", cost=1.0).allowed is True
    assert closed_limiter.allow("u2", cost=1.0).allowed is False
    calls_before_err = closed_primary.allow_calls
    closed_primary.fail = True
    with pytest.raises(RuntimeError, match="transient refund failure"):
        closed_limiter.refund("u2", amount=1.0)
    closed_primary.fail = False
    # Cache was invalidated despite the exception -> next allow() reaches primary.
    assert closed_limiter.allow("u2", cost=1.0).allowed is False
    assert closed_primary.allow_calls == calls_before_err + 1

    # fail_open=True does not pollute cache.
    open_primary = _FlakySyncPrimary(MemoryBackend())
    open_limiter = RateLimiter(
        open_primary,
        capacity=1.0,
        refill_rate=0.1,
        fail_open=True,
        rejection_cache=True,
    )
    open_primary.fail = True
    assert open_limiter.allow("u3", cost=1.0).allowed is True
    open_primary.fail = False
    assert open_limiter.allow("u3", cost=1.0).allowed is True


@pytest.mark.asyncio
async def test_async_fallback_aba_race_refund_error_and_parity() -> None:
    # 1. Async fallback rejection must NOT poison cache after primary recovery.
    primary = _FlakyAsyncPrimary(AsyncMemoryBackend())
    fb_limiter = AsyncRateLimiter(
        primary,
        capacity=1.0,
        refill_rate=0.1,
        fallback=AsyncMemoryBackend(),
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    primary.fail = True
    assert (await fb_limiter.allow("a1", cost=1.0)).allowed is True
    assert (await fb_limiter.allow("a1", cost=1.0)).allowed is False
    primary.fail = False
    assert (await fb_limiter.allow("a1", cost=1.0)).allowed is True

    # 2. In-flight allow() vs refund() ABA race must NOT cache stale rejection.
    entered = asyncio.Event()
    release = asyncio.Event()
    gated = _GatedAsyncBackend(entered, release)
    aba_limiter = AsyncRateLimiter(
        gated,
        capacity=10.0,
        refill_rate=0.1,
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    task = asyncio.create_task(aba_limiter.allow("aba", cost=5.0))
    await entered.wait()
    await aba_limiter.refund("aba", amount=10.0)
    release.set()
    stale = await task
    assert stale.allowed is False
    # Stale rejection was NOT recorded -> next allow() reaches backend and succeeds.
    assert (await aba_limiter.allow("aba", cost=5.0)).allowed is True
    assert gated.allow_calls == 2

    # 3. Same ABA protection with clear_rejection_cache().
    entered2 = asyncio.Event()
    release2 = asyncio.Event()
    gated2 = _GatedAsyncBackend(entered2, release2)
    aba_limiter2 = AsyncRateLimiter(
        gated2,
        capacity=10.0,
        refill_rate=0.1,
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    task2 = asyncio.create_task(aba_limiter2.allow("aba2", cost=5.0))
    await entered2.wait()
    aba_limiter2.clear_rejection_cache()
    release2.set()
    assert (await task2).allowed is False
    assert (await aba_limiter2.allow("aba2", cost=5.0)).allowed is True

    # 4. Async refund() failure with fail_open=False still invalidates cache.
    closed_primary = _FlakyAsyncPrimary(AsyncMemoryBackend())
    closed_limiter = AsyncRateLimiter(
        closed_primary,
        capacity=1.0,
        refill_rate=0.1,
        fail_open=False,
        rejection_cache=True,
    )
    assert (await closed_limiter.allow("rerr", cost=1.0)).allowed is True
    assert (await closed_limiter.allow("rerr", cost=1.0)).allowed is False
    calls_before = closed_primary.allow_calls
    closed_primary.fail = True
    with pytest.raises(RuntimeError, match="transient async refund failure"):
        await closed_limiter.refund("rerr", amount=1.0)
    closed_primary.fail = False
    assert (await closed_limiter.allow("rerr", cost=1.0)).allowed is False
    assert closed_primary.allow_calls == calls_before + 1

    # 5. Async parity: flood short-circuit, peek, reconcile, acquire, clear.
    spy = _CountingAsyncSpy(AsyncMemoryBackend())
    limiter = AsyncRateLimiter(
        spy,
        capacity=10.0,
        refill_rate=0.5,
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    assert (await limiter.allow("u:async", cost=7.0)).allowed is True
    assert (await limiter.allow("u:async", cost=5.0)).allowed is False
    assert spy.allow_calls == 2
    for _ in range(20):
        assert (await limiter.allow("u:async", cost=5.0)).allowed is False
    assert spy.allow_calls == 2
    assert (await limiter.allow("u:async", cost=0.0)).allowed is True
    assert spy.allow_calls == 3
    assert (await limiter.allow("u:async", cost=1.0)).allowed is True
    assert spy.allow_calls == 4
    await limiter.reconcile("u:async", estimated=10.0, actual=0.0)
    assert (await limiter.allow("u:async", cost=5.0)).allowed is True
    assert spy.allow_calls == 5

    acq = AsyncRateLimiter(
        AsyncMemoryBackend(),
        capacity=1.0,
        refill_rate=40.0,
        rejection_cache=True,
    )
    assert (await acq.acquire("k", cost=1.0, timeout=0.5)).allowed is True
    assert (await acq.acquire("k", cost=1.0, timeout=0.5)).allowed is True


def test_cost_exceeds_oversized_key_consume_defaults_and_buggy_backends() -> None:
    # Default rejection_cache=False does not cache, clear_rejection_cache() is a no-op.
    default_spy = _CountingSyncSpy(MemoryBackend())
    default_lim = RateLimiter(default_spy, capacity=1.0, refill_rate=0.1)
    assert default_lim.allow("k", cost=1.0).allowed is True
    assert default_lim.allow("k", cost=1.0).allowed is False
    assert default_lim.allow("k", cost=1.0).allowed is False
    assert default_spy.allow_calls == 3
    default_lim.clear_rejection_cache()

    # Constructor validation.
    with pytest.raises(TypeError):
        RateLimiter(MemoryBackend(), 10.0, 1.0, rejection_cache=1)  # type: ignore[arg-type]
    for bad_keys in (True, "10"):
        with pytest.raises(TypeError):
            RateLimiter(
                MemoryBackend(),
                10.0,
                1.0,
                rejection_cache=True,
                rejection_cache_max_keys=bad_keys,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        RateLimiter(MemoryBackend(), 10.0, 1.0, rejection_cache=True, rejection_cache_max_keys=0)
    for bad_ttl in (0.0, -1.0, math.nan, math.inf, 86_401.0):
        with pytest.raises(ValueError):
            RateLimiter(
                MemoryBackend(),
                10.0,
                1.0,
                rejection_cache=True,
                rejection_cache_max_ttl=bad_ttl,
            )

    # Oversized key caching, refund(0)/consume() non-invalidation, CostExceedsCapacityError.
    spy = _CountingSyncSpy(MemoryBackend())
    lim = RateLimiter(
        spy, capacity=5.0, refill_rate=0.2, rejection_cache=True, rejection_cache_max_ttl=5.0
    )
    huge_key = "x" * 2000
    assert lim.allow(huge_key, cost=5.0).allowed is True
    assert lim.allow(huge_key, cost=5.0).allowed is False
    assert spy.allow_calls == 2
    assert lim.allow(huge_key, cost=5.0).allowed is False
    assert spy.allow_calls == 2

    with pytest.raises(CostExceedsCapacityError):
        lim.allow(huge_key, cost=6.0)

    lim.refund(huge_key, amount=0.0)
    lim.consume(huge_key, cost=1.0)
    assert lim.allow(huge_key, cost=5.0).allowed is False
    assert spy.allow_calls == 2

    lim.refund(huge_key, amount=10.0)
    assert lim.allow(huge_key, cost=5.0).allowed is True
    assert spy.allow_calls == 3

    # Buggy backends returning non-finite, huge int, bool, or negative metadata never crash.
    buggy_cases = [
        (0.0, 0.0, 1.0),
        (math.nan, 0.0, 1.0),
        (math.inf, 0.0, 1.0),
        (1.0, math.nan, 1.0),
        (1.0, 0.0, math.nan),
        (1.0, 0.0, -1.0),
        (True, 0.0, 1.0),
        (10**400, 0.0, 1.0),
    ]
    for retry_after, remaining, reset_after in buggy_cases:
        buggy = _BuggyRejectBackend(retry_after, remaining, reset_after)
        blim = RateLimiter(buggy, capacity=1.0, refill_rate=1.0, rejection_cache=True)
        assert blim.allow("k", cost=1.0).allowed is False
        blim.allow("k", cost=1.0)


def test_rust_rejection_cache_multithreaded_barrier_concurrency() -> None:
    cache = RustRejectionCache(max_keys=64, max_ttl=1.0)
    workers = 64
    barrier = Barrier(workers)

    def worker(idx: int) -> None:
        barrier.wait()
        key = f"hot:{idx % 8}"
        for step in range(50):
            mode = (idx + step) % 5
            if mode == 0:
                ep = cache.epoch()
                cache.record(key, 1.0, 10.0, 0.0, 2.0, 1.0, 5.0, expected_epoch=ep)
            elif mode == 1:
                hit = cache.check(key, 1.0)
                if hit is not None:
                    assert hit[1] > 0.0
            elif mode == 2:
                cache.invalidate(key)
            elif mode == 3:
                cache.len()
            else:
                cache.clear()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, i) for i in range(workers)]
        for fut in futures:
            fut.result()
