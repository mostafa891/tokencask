"""Comprehensive tests for RustMemoryEngine, MemoryBackend, AsyncMemoryBackend, and limiters."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tokencask import (
    AsyncBackend,
    AsyncMemoryBackend,
    AsyncRateLimiter,
    CostExceedsCapacityError,
    MemoryBackend,
    RateLimiter,
    RateLimitError,
    RateLimitResult,
    SyncBackend,
)
from tokencask.core.models import normalize_key


class _FailingSyncBackend:
    """Test double that raises ConnectionError on all storage operations."""

    def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        raise ConnectionError("primary sync backend down")

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        raise ConnectionError("primary sync backend down")

    def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        raise ConnectionError("primary sync backend down")


class _FailingAsyncBackend:
    """Async test double that raises ConnectionError on all storage operations."""

    async def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        raise ConnectionError("primary async backend down")

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        raise ConnectionError("primary async backend down")

    async def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        raise ConnectionError("primary async backend down")


def test_protocols_and_exceptions() -> None:
    assert isinstance(MemoryBackend(), SyncBackend)
    assert isinstance(AsyncMemoryBackend(), AsyncBackend)
    assert issubclass(CostExceedsCapacityError, RateLimitError)
    assert issubclass(CostExceedsCapacityError, ValueError)


def test_basic_allow_reject_and_non_mutating_peek() -> None:
    backend = MemoryBackend()
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=1e-6)

    # Peek on an unseen key must not allocate a bucket.
    peek_empty = limiter.allow("user:1", cost=0.0)
    assert peek_empty.allowed is True
    assert peek_empty.remaining == 10.0
    assert peek_empty.retry_after == 0.0
    assert peek_empty.reset_after == 0.0
    assert len(backend) == 0

    first = limiter.allow("user:1", cost=6.0)
    assert first.allowed is True
    assert first.limit == 10.0
    assert first.remaining == pytest.approx(4.0, abs=1e-3)
    assert first.retry_after == 0.0
    assert first.reset_after == pytest.approx(6.0 / 1e-6, rel=1e-2)
    assert len(backend) == 1

    # Rejection must NOT deduct tokens and must compute exact retry_after / reset_after.
    rejected = limiter.allow("user:1", cost=5.0)
    assert rejected.allowed is False
    assert rejected.remaining == pytest.approx(4.0, abs=1e-3)
    assert rejected.retry_after == pytest.approx((5.0 - 4.0) / 1e-6, rel=1e-2)
    assert rejected.reset_after == pytest.approx((10.0 - 4.0) / 1e-6, rel=1e-2)

    # Peek confirms balance remained intact (~4.0).
    peek_after = limiter.allow("user:1", cost=0.0)
    assert peek_after.allowed is True
    assert peek_after.remaining == pytest.approx(4.0, abs=1e-3)

    # Exact capacity boundary succeeds with remaining == 0.0.
    exact = limiter.allow("exact-cap", cost=10.0)
    assert exact.allowed is True
    assert exact.remaining == 0.0
    assert exact.reset_after == pytest.approx(10.0 / 1e-6, rel=1e-2)


def test_refill_accuracy_over_time() -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=10.0, refill_rate=20.0)

    drained = limiter.allow("refill-key", cost=10.0)
    t_after_drain = time.monotonic()
    assert drained.allowed is True
    assert drained.remaining == pytest.approx(0.0, abs=1e-3)

    time.sleep(0.12)

    t_before_peek = time.monotonic()
    peek = limiter.allow("refill-key", cost=0.0)
    t_after_peek = time.monotonic()

    min_expected = min(10.0, max(0.0, t_before_peek - t_after_drain) * 20.0)
    max_expected = min(10.0, max(0.0, t_after_peek - t_after_drain) * 20.0)
    assert min_expected - 0.15 <= peek.remaining <= max_expected + 0.15

    # Refill caps cleanly at capacity with reset_after == 0.0.
    cap_limiter = RateLimiter(MemoryBackend(), capacity=2.0, refill_rate=100.0)
    cap_limiter.allow("cap-key", cost=2.0)
    time.sleep(0.05)
    full_peek = cap_limiter.allow("cap-key", cost=0.0)
    assert full_peek.remaining == 2.0
    assert full_peek.reset_after == 0.0


def test_llm_consume_debt_refund_and_reconcile() -> None:
    backend = MemoryBackend()
    limiter = RateLimiter(backend, capacity=100.0, refill_rate=1e-6, max_debt=25.0)

    # Reserve estimated tokens.
    reserved = limiter.allow("llm:user", cost=60.0)
    assert reserved.allowed is True
    assert reserved.remaining == pytest.approx(40.0, abs=1e-3)

    # Actual usage lower than estimate -> refund difference (60 - 20 = 40).
    reconciled_down = limiter.reconcile("llm:user", estimated=60.0, actual=20.0)
    assert reconciled_down.remaining == pytest.approx(80.0, abs=1e-3)

    # Actual usage equal to estimate -> non-mutating peek.
    reconciled_eq = limiter.reconcile("llm:user", estimated=20.0, actual=20.0)
    assert reconciled_eq.remaining == pytest.approx(80.0, abs=1e-3)

    # Actual usage higher than estimate -> force_consume clamps at -max_debt (-25).
    reconciled_up = limiter.reconcile("llm:user", estimated=10.0, actual=150.0)
    assert reconciled_up.allowed is True
    assert reconciled_up.remaining == pytest.approx(-25.0, abs=1e-3)

    # Subsequent allow() fails while in debt and reports retry_after covering debt + cost.
    blocked = limiter.allow("llm:user", cost=5.0)
    assert blocked.allowed is False
    assert blocked.retry_after == pytest.approx(30.0 / 1e-6, rel=1e-2)

    # Refund on an unseen key is a clean no-op returning full capacity.
    unseen_refund = limiter.refund("never-seen", amount=50.0)
    assert unseen_refund.allowed is True
    assert unseen_refund.remaining == 100.0
    assert len(backend) == 1

    # Refund caps at capacity.
    capped = limiter.refund("llm:user", amount=500.0)
    assert capped.remaining == 100.0


def test_consume_unbounded_debt_and_zero_noops() -> None:
    backend = MemoryBackend()
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=1e-6, max_debt=None)

    # Zero-cost consume and refund on unseen key do not allocate.
    assert limiter.consume("unseen", cost=0.0).remaining == 10.0
    assert limiter.refund("unseen", amount=0.0).remaining == 10.0
    assert len(backend) == 0

    # consume() with cost > capacity does NOT raise CostExceedsCapacityError.
    oversized = limiter.consume("debt-key", cost=25.0)
    assert oversized.allowed is True
    assert oversized.remaining == pytest.approx(-15.0, abs=1e-3)

    # Zero-cost consume/refund on existing key do not mutate state.
    assert limiter.consume("debt-key", cost=0.0).remaining == pytest.approx(-15.0, abs=1e-3)
    assert limiter.refund("debt-key", amount=0.0).remaining == pytest.approx(-15.0, abs=1e-3)


def test_max_debt_zero_normalizes_negative_zero() -> None:
    limiter = RateLimiter(MemoryBackend(), capacity=10.0, refill_rate=1e-6, max_debt=0.0)
    res = limiter.consume("zero-debt", cost=25.0)
    assert res.remaining == 0.0
    assert math.copysign(1.0, res.remaining) > 0.0


def test_validation_and_key_safety() -> None:
    backend = MemoryBackend()
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=2.0)

    with pytest.raises(CostExceedsCapacityError, match="exceeds bucket capacity"):
        limiter.allow("user:1", cost=11.0)
    assert len(backend) == 0

    for bad_num in (-1.0, float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises(ValueError, match="cost|finite"):
            limiter.allow("user:1", cost=bad_num)
        with pytest.raises(ValueError, match="amount|finite"):
            limiter.refund("user:1", amount=bad_num)
        with pytest.raises(ValueError, match="max_debt|finite"):
            RateLimiter(backend, capacity=10.0, refill_rate=1.0, max_debt=bad_num)
        with pytest.raises(ValueError, match="max_debt|finite"):
            backend.consume("tg:user:1", 10.0, 1.0, 1.0, max_debt=bad_num)
        with pytest.raises(ValueError, match="estimated|finite"):
            limiter.reconcile("user:1", estimated=bad_num, actual=1.0)
        with pytest.raises(ValueError, match="actual|finite"):
            limiter.reconcile("user:1", estimated=1.0, actual=bad_num)

    with pytest.raises(TypeError, match="finite number"):
        limiter.allow("user:1", cost=True)
    with pytest.raises(TypeError, match="finite number"):
        limiter.refund("user:1", amount=True)
    with pytest.raises(TypeError, match="finite number"):
        RateLimiter(backend, capacity=True, refill_rate=1.0)
    with pytest.raises(TypeError, match="finite number"):
        RateLimiter(backend, capacity=10.0, refill_rate=True)
    with pytest.raises(TypeError, match="finite number"):
        RateLimiter(backend, capacity=10.0, refill_rate=1.0, max_debt=True)
    with pytest.raises(TypeError, match="finite number"):
        limiter.reconcile("user:1", estimated=True, actual=1.0)

    with pytest.raises(ValueError, match="empty"):
        limiter.allow("", cost=1.0)

    with pytest.raises(TypeError, match="str"):
        limiter.allow(123, cost=1.0)  # type: ignore[arg-type]

    for bad_cap in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="capacity|finite"):
            RateLimiter(backend, capacity=bad_cap, refill_rate=1.0)

    for bad_rate in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="refill_rate|finite"):
            RateLimiter(backend, capacity=10.0, refill_rate=bad_rate)

    with pytest.raises(ValueError, match="max_keys"):
        MemoryBackend(max_keys=0)
    with pytest.raises(ValueError, match="max_keys"):
        MemoryBackend(max_keys=True)

    with pytest.raises(TypeError, match="max_key_length"):
        RateLimiter(backend, capacity=10.0, refill_rate=1.0, max_key_length=True)
    with pytest.raises(TypeError, match="key_prefix"):
        RateLimiter(backend, capacity=10.0, refill_rate=1.0, key_prefix=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_key_length"):
        RateLimiter(backend, capacity=10.0, refill_rate=1.0, max_key_length=32)

    # Long keys (including multi-byte UTF-8) are hashed deterministically and isolated.
    long_key_a = "مستخدم-" * 80 + "1"
    long_key_b = "مستخدم-" * 80 + "2"
    norm_a = normalize_key("tg:", long_key_a, max_length=128)
    norm_b = normalize_key("tg:", long_key_b, max_length=128)
    assert norm_a.startswith("tg:sha256:")
    assert norm_a != norm_b
    assert len(norm_a.encode("utf-8")) <= 128
    assert norm_a == normalize_key("tg:", long_key_a, max_length=128)

    limiter.allow(long_key_a, cost=8.0)
    assert limiter.allow(long_key_b, cost=0.0).remaining == 10.0


def test_resilience_fallback_and_fail_open_chain(caplog: pytest.LogCaptureFixture) -> None:
    # 1. Primary fails -> fallback Rust MemoryBackend takes over and logs warning.
    with caplog.at_level(logging.WARNING, logger="tokencask"):
        with_fallback = RateLimiter(
            _FailingSyncBackend(),
            capacity=10.0,
            refill_rate=1e-6,
            fallback=MemoryBackend(),
        )
        res1 = with_fallback.allow("k1", cost=4.0)
    assert res1.allowed is True
    assert res1.remaining == pytest.approx(6.0, abs=1e-3)
    assert "Rate limiter backend error (allow)" in caplog.text

    # 2. Primary fails without fallback -> fail_open=True allows, fail_open=False raises.
    no_fb_open = RateLimiter(
        _FailingSyncBackend(),
        capacity=10.0,
        refill_rate=1.0,
        fallback=None,
        fail_open=True,
    )
    assert no_fb_open.allow("k-no-fb", cost=2.0).allowed is True

    no_fb_closed = RateLimiter(
        _FailingSyncBackend(),
        capacity=10.0,
        refill_rate=1.0,
        fallback=None,
        fail_open=False,
    )
    with pytest.raises(ConnectionError, match="primary sync backend down"):
        no_fb_closed.allow("k-no-fb", cost=2.0)

    # 3. Both primary and fallback fail -> fail_open=True allows, fail_open=False raises.
    double_fail_open = RateLimiter(
        _FailingSyncBackend(),
        capacity=10.0,
        refill_rate=1.0,
        fallback=_FailingSyncBackend(),
        fail_open=True,
    )
    open_res = double_fail_open.allow("k2", cost=3.0)
    assert open_res.allowed is True
    assert open_res.remaining == 10.0

    double_fail_closed = RateLimiter(
        _FailingSyncBackend(),
        capacity=10.0,
        refill_rate=1.0,
        fallback=_FailingSyncBackend(),
        fail_open=False,
    )
    with pytest.raises(ConnectionError, match="primary sync backend down"):
        double_fail_closed.allow("k2", cost=3.0)

    # 4. Validation errors are never swallowed even when fail_open=True.
    with pytest.raises(CostExceedsCapacityError):
        double_fail_open.allow("k2", cost=99.0)


def test_bounded_eviction_and_clear() -> None:
    backend = MemoryBackend(max_keys=50)
    limiter = RateLimiter(backend, capacity=10.0, refill_rate=1.0)

    for idx in range(500):
        res = limiter.allow(f"key:{idx}", cost=1.0)
        assert res.allowed is True

    assert len(backend) <= 50
    backend.clear()
    assert len(backend) == 0


def test_100_threads_concurrency_no_race_conditions() -> None:
    """Fires 100 threads simultaneously against one key; exactly 50 must succeed."""
    limiter = RateLimiter(MemoryBackend(max_keys=100), capacity=50.0, refill_rate=1e-6)

    num_threads = 100
    barrier = Barrier(num_threads, timeout=10.0)

    def worker() -> RateLimitResult:
        barrier.wait()
        return limiter.allow("hot-key", cost=1.0)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = [pool.submit(worker) for _ in range(num_threads)]
        results = [f.result() for f in futures]

    assert sum(1 for r in results if r.allowed) == 50
    assert sum(1 for r in results if not r.allowed) == 50


def test_concurrent_consume_refund_and_eviction() -> None:
    """Verifies lost-update freedom on consume/refund and deadlock-free bounded eviction."""
    limiter = RateLimiter(MemoryBackend(max_keys=100), capacity=1000.0, refill_rate=1e-6)
    limiter.consume("bal", cost=500.0)  # Start at 500 so +/- deltas never clamp at 0 or 1000.

    total_threads = 100
    barrier = Barrier(total_threads, timeout=10.0)

    def mutate(idx: int) -> RateLimitResult:
        barrier.wait()
        if idx % 2 == 0:
            return limiter.consume("bal", cost=2.0)  # 50 * -2 = -100
        return limiter.refund("bal", amount=1.0)  # 50 * +1 = +50

    with ThreadPoolExecutor(max_workers=total_threads) as pool:
        futures = [pool.submit(mutate, i) for i in range(total_threads)]
        for f in futures:
            f.result()

    final = limiter.allow("bal", cost=0.0)
    assert final.remaining == pytest.approx(450.0, abs=1e-2)

    # 50-thread concurrent eviction stress test across 1,500 distinct keys.
    evict_backend = MemoryBackend(max_keys=50)
    evict_limiter = RateLimiter(evict_backend, capacity=10.0, refill_rate=1.0)

    def churn(tid: int) -> None:
        for i in range(30):
            assert evict_limiter.allow(f"t-{tid}-k-{i}", cost=1.0).allowed is True

    with ThreadPoolExecutor(max_workers=50) as pool:
        for evict_future in [pool.submit(churn, t) for t in range(50)]:
            evict_future.result()

    assert len(evict_backend) <= 50


@pytest.mark.asyncio
async def test_async_memory_limiter_and_resilience() -> None:
    backend = AsyncMemoryBackend()
    limiter = AsyncRateLimiter(backend, capacity=20.0, refill_rate=1e-6, max_debt=10.0)

    results = await asyncio.gather(
        *[limiter.allow("async-hot", cost=1.0) for _ in range(30)]
    )
    assert sum(1 for r in results if r.allowed) == 20
    assert sum(1 for r in results if not r.allowed) == 10

    # Exercise all 3 reconcile branches on an actively deducted key.
    await limiter.allow("async-reconcile", cost=15.0)  # remaining = 5.0
    down = await limiter.reconcile("async-reconcile", estimated=15.0, actual=5.0)
    assert down.remaining == pytest.approx(15.0, abs=1e-3)

    eq = await limiter.reconcile("async-reconcile", estimated=5.0, actual=5.0)
    assert eq.remaining == pytest.approx(15.0, abs=1e-3)

    up = await limiter.reconcile("async-reconcile", estimated=5.0, actual=15.0)
    assert up.remaining == pytest.approx(5.0, abs=1e-3)

    # Async fallback & fail_open / fail_closed / validation checks.
    fb_limiter = AsyncRateLimiter(
        _FailingAsyncBackend(),
        capacity=10.0,
        refill_rate=1e-6,
        fallback=AsyncMemoryBackend(),
    )
    fb_res = await fb_limiter.consume("fb-key", cost=4.0)
    assert fb_res.remaining == pytest.approx(6.0, abs=1e-3)

    open_limiter = AsyncRateLimiter(
        _FailingAsyncBackend(),
        capacity=10.0,
        refill_rate=1.0,
        fail_open=True,
    )
    assert (await open_limiter.allow("open-key", cost=2.0)).allowed is True
    with pytest.raises(CostExceedsCapacityError):
        await open_limiter.allow("open-key", cost=50.0)

    closed_limiter = AsyncRateLimiter(
        _FailingAsyncBackend(),
        capacity=10.0,
        refill_rate=1.0,
        fallback=_FailingAsyncBackend(),
        fail_open=False,
    )
    with pytest.raises(ConnectionError, match="primary async backend down"):
        await closed_limiter.refund("fb-key", amount=1.0)
