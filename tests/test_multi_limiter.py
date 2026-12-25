"""Tests for MultiRateLimiter and AsyncMultiRateLimiter (RPM + TPM, hash tags, resilience)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

import pytest

from tokencask import (
    AsyncMemoryBackend,
    AsyncMultiRateLimiter,
    CostExceedsCapacityError,
    LimitRule,
    MemoryBackend,
    MultiRateLimiter,
    RateLimitResult,
    RateLimitTimeoutError,
)


class _SpySyncMultiBackend:
    def __init__(self, inner: MemoryBackend) -> None:
        self._inner = inner
        self.allow_calls = 0
        self.last_keys: list[str] = []
        self.fail = False

    def allow_many(
        self, items: Sequence[tuple[str, float, float, float]]
    ) -> list[RateLimitResult]:
        self.allow_calls += 1
        self.last_keys = [it[0] for it in items]
        if self.fail:
            raise RuntimeError("primary multi down")
        return self._inner.allow_many(items)

    def consume_many(
        self, items: Sequence[tuple[str, float, float, float, float | None]]
    ) -> list[RateLimitResult]:
        self.last_keys = [it[0] for it in items]
        if self.fail:
            raise RuntimeError("primary multi down")
        return self._inner.consume_many(items)

    def refund_many(
        self, items: Sequence[tuple[str, float, float, float]]
    ) -> list[RateLimitResult]:
        self.last_keys = [it[0] for it in items]
        if self.fail:
            raise RuntimeError("primary multi down")
        return self._inner.refund_many(items)


class _GatedAsyncMultiBackend:
    def __init__(self, entered: asyncio.Event, release: asyncio.Event) -> None:
        self._entered = entered
        self._release = release
        self._inner = AsyncMemoryBackend()
        self._armed = True
        self.allow_calls = 0

    async def allow_many(
        self, items: Sequence[tuple[str, float, float, float]]
    ) -> list[RateLimitResult]:
        self.allow_calls += 1
        if self._armed:
            self._armed = False
            self._entered.set()
            await self._release.wait()
            return [
                RateLimitResult(False, cap, 0.0, 5.0, 5.0)
                for _, cap, _, _ in items
            ]
        return await self._inner.allow_many(items)

    async def consume_many(
        self, items: Sequence[tuple[str, float, float, float, float | None]]
    ) -> list[RateLimitResult]:
        return await self._inner.consume_many(items)

    async def refund_many(
        self, items: Sequence[tuple[str, float, float, float]]
    ) -> list[RateLimitResult]:
        return await self._inner.refund_many(items)


def _ai_rules() -> list[LimitRule]:
    return [
        LimitRule(name="rpm", capacity=5.0, refill_rate=0.5, default_cost=1.0),
        LimitRule(name="tpm", capacity=1000.0, refill_rate=100.0, default_cost=100.0, max_debt=200.0),
    ]


def test_multi_limiter_rpm_tpm_lifecycle_and_hash_tags() -> None:
    spy = _SpySyncMultiBackend(MemoryBackend())
    with pytest.raises(ValueError):
        MultiRateLimiter(spy, [])
    with pytest.raises(ValueError, match="duplicate rule"):
        MultiRateLimiter(
            spy,
            [LimitRule("rpm", 5.0, 1.0), LimitRule("rpm", 10.0, 1.0)],
        )
    for bad_prefix in ("app{}", "{prod}:", "a{b"):
        with pytest.raises(ValueError, match="key_prefix"):
            MultiRateLimiter(spy, _ai_rules(), key_prefix=bad_prefix)
    with pytest.raises(ValueError, match="max_key_length"):
        MultiRateLimiter(spy, _ai_rules(), max_key_length=40)

    # Special/long rule names are deterministically hashed to cluster-safe suffixes.
    special_lim = MultiRateLimiter(
        spy,
        [LimitRule("a:b{c}", 5.0, 1.0), LimitRule("x" * 50, 5.0, 1.0)],
    )
    special_lim.allow("u")
    assert all(k.startswith("tg:{u}:r:") for k in spy.last_keys)

    limiter = MultiRateLimiter(spy, _ai_rules())

    with pytest.raises(ValueError, match="unknown limit rule"):
        limiter.allow("user:1", {"bad": 1.0})
    with pytest.raises(CostExceedsCapacityError):
        limiter.allow("user:1", {"tpm": 1500.0})

    # Normal key gets wrapped in Redis Cluster Hash Tag `{user:1}`.
    r1 = limiter.allow("user:1", {"tpm": 600.0})
    assert r1.allowed is True
    assert r1.blocking_rule is None
    assert r1.results["rpm"].remaining == pytest.approx(4.0, abs=1e-2)
    assert r1.results["tpm"].remaining == pytest.approx(400.0, abs=1e-2)
    assert spy.last_keys == ["tg:{user:1}:rpm", "tg:{user:1}:tpm"]

    # Braces injection or oversized key is deterministically hashed inside `{sha256:...}`.
    limiter.allow("bad{tag}user")
    assert spy.last_keys[0].startswith("tg:{sha256:")
    assert spy.last_keys[0].endswith(":rpm")
    assert spy.last_keys[1].endswith(":tpm")

    limiter.allow("x" * 2000)
    assert spy.last_keys[0].startswith("tg:{sha256:")

    # TPM rejects (500 > 400) while RPM passes (1 <= 4) -> neither deducted.
    denied = limiter.allow("user:1", {"rpm": 1.0, "tpm": 500.0})
    assert denied.allowed is False
    assert denied.blocking_rule == "tpm"
    assert denied.retry_after > 0.0

    # consume() with max_debt clamp, refund(), and mixed reconcile().
    c = limiter.consume("user:1", {"tpm": 2000.0})
    assert c.results["tpm"].remaining == pytest.approx(-200.0, abs=1e-1)
    ref = limiter.refund("user:1", {"tpm": 500.0})
    assert ref.results["tpm"].remaining == pytest.approx(300.0, abs=5.0)
    rec = limiter.reconcile("user:1", {"rpm": 1.0, "tpm": 500.0}, {"rpm": 2.0, "tpm": 100.0})
    assert rec.allowed is True
    assert rec.results["tpm"].remaining > 600.0

    # Equal reconcile (no-op peek) on indebted bucket stays allowed=True.
    limiter.consume("indebted", {"tpm": 1500.0})
    noop_rec = limiter.reconcile("indebted", {"tpm": 10.0}, {"tpm": 10.0})
    assert noop_rec.allowed is True
    assert noop_rec.results["tpm"].remaining < 0.0


def test_multi_limiter_acquire_fail_fast_and_jitter() -> None:
    limiter = MultiRateLimiter(
        MemoryBackend(),
        [
            LimitRule("rpm", capacity=2.0, refill_rate=20.0),
            LimitRule("tpm", capacity=100.0, refill_rate=1000.0),
        ],
    )
    assert limiter.acquire("u", {"rpm": 2.0, "tpm": 100.0}, timeout=0.0).allowed is True
    t0 = time.monotonic()
    res = limiter.acquire("u", {"rpm": 1.0, "tpm": 50.0}, timeout=1.0, jitter=0.002)
    assert res.allowed is True
    assert time.monotonic() - t0 >= 0.03

    slow = MultiRateLimiter(
        MemoryBackend(),
        [
            LimitRule("rpm", capacity=1.0, refill_rate=0.1),
            LimitRule("tpm", capacity=100.0, refill_rate=100.0),
        ],
    )
    assert slow.acquire("s", {"rpm": 1.0, "tpm": 10.0}, timeout=0.0).allowed is True
    t1 = time.monotonic()
    with pytest.raises(RateLimitTimeoutError) as exc_info:
        slow.acquire("s", {"rpm": 1.0, "tpm": 10.0}, timeout=0.2)
    assert time.monotonic() - t1 < 0.1
    assert "rpm" in str(exc_info.value)
    assert exc_info.value.result is not None
    assert exc_info.value.result.allowed is False


def test_multi_limiter_resilience_fallback_and_rejection_cache() -> None:
    # Rejection cache short-circuits floods with zero extra backend calls.
    spy = _SpySyncMultiBackend(MemoryBackend())
    cached_lim = MultiRateLimiter(
        spy,
        [
            LimitRule("rpm", capacity=10.0, refill_rate=0.1),
            LimitRule("tpm", capacity=100.0, refill_rate=1.0),
        ],
        rejection_cache=True,
        rejection_cache_max_ttl=5.0,
    )
    assert cached_lim.allow("u", {"rpm": 1.0, "tpm": 90.0}).allowed is True
    assert cached_lim.allow("u", {"rpm": 1.0, "tpm": 50.0}).allowed is False
    assert spy.allow_calls == 2
    for _ in range(25):
        blocked = cached_lim.allow("u", {"rpm": 1.0, "tpm": 50.0})
        assert blocked.allowed is False
        assert blocked.blocking_rule == "tpm"
    assert spy.allow_calls == 2

    # Smaller TPM request bypasses cache.
    assert cached_lim.allow("u", {"rpm": 1.0, "tpm": 5.0}).allowed is True
    assert spy.allow_calls == 3

    # refund() invalidates cache.
    cached_lim.refund("u", {"tpm": 100.0})
    assert cached_lim.allow("u", {"rpm": 1.0, "tpm": 50.0}).allowed is True
    assert spy.allow_calls == 4

    # Fallback rejection must NOT poison rejection cache after primary recovery.
    spy.fail = True
    fb = MemoryBackend()
    fb_lim = MultiRateLimiter(
        spy,
        [LimitRule("rpm", capacity=1.0, refill_rate=0.1)],
        fallback=fb,
        rejection_cache=True,
    )
    assert fb_lim.allow("fbu").allowed is True
    assert fb_lim.allow("fbu").allowed is False
    spy.fail = False
    assert fb_lim.allow("fbu").allowed is True

    # fail_open=True / False without fallback.
    spy.fail = True
    open_lim = MultiRateLimiter(spy, [LimitRule("rpm", 1.0, 0.1)], fail_open=True)
    assert open_lim.allow("o").allowed is True
    closed_lim = MultiRateLimiter(spy, [LimitRule("rpm", 1.0, 0.1)], fail_open=False)
    with pytest.raises(RuntimeError, match="primary multi down"):
        closed_lim.allow("o")

    # refund() transport error with fail_open=False still invalidates rejection cache.
    spy2 = _SpySyncMultiBackend(MemoryBackend())
    cerr_lim = MultiRateLimiter(
        spy2,
        [LimitRule("rpm", 1.0, 0.1)],
        fail_open=False,
        rejection_cache=True,
    )
    assert cerr_lim.allow("re").allowed is True
    assert cerr_lim.allow("re").allowed is False
    calls_before = spy2.allow_calls
    spy2.fail = True
    with pytest.raises(RuntimeError, match="primary multi down"):
        cerr_lim.refund("re", {"rpm": 1.0})
    spy2.fail = False
    assert cerr_lim.allow("re").allowed is False
    assert spy2.allow_calls == calls_before + 1


@pytest.mark.asyncio
async def test_async_multi_limiter_aba_acquire_and_cancel() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    gated = _GatedAsyncMultiBackend(entered, release)
    limiter = AsyncMultiRateLimiter(
        gated,
        [
            LimitRule("rpm", capacity=10.0, refill_rate=0.5),
            LimitRule("tpm", capacity=100.0, refill_rate=5.0),
        ],
        rejection_cache=True,
    )
    task = asyncio.create_task(limiter.allow("aba", {"rpm": 1.0, "tpm": 50.0}))
    await entered.wait()
    await limiter.refund("aba", {"tpm": 100.0})
    release.set()
    assert (await task).allowed is False
    # Stale rejection ignored due to epoch bump -> next allow() succeeds.
    assert (await limiter.allow("aba", {"rpm": 1.0, "tpm": 50.0})).allowed is True
    assert gated.allow_calls == 2

    # Async acquire() cancellation & fail-fast timeout.
    slow = AsyncMultiRateLimiter(
        AsyncMemoryBackend(),
        [LimitRule("rpm", capacity=1.0, refill_rate=0.1)],
    )
    assert (await slow.acquire("c", timeout=0.0)).allowed is True
    with pytest.raises(RateLimitTimeoutError):
        await slow.acquire("c", timeout=0.2)
    waiter = asyncio.create_task(slow.acquire("c", timeout=None))
    await asyncio.sleep(0.02)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    # Async fallback recovery without poisoning cache + consume/reconcile.
    class _FlakyAsyncMulti:
        def __init__(self) -> None:
            self._inner = AsyncMemoryBackend()
            self.fail = False

        async def allow_many(
            self, items: Sequence[tuple[str, float, float, float]]
        ) -> list[RateLimitResult]:
            if self.fail:
                raise RuntimeError("async primary down")
            return await self._inner.allow_many(items)

        async def consume_many(
            self, items: Sequence[tuple[str, float, float, float, float | None]]
        ) -> list[RateLimitResult]:
            if self.fail:
                raise RuntimeError("async primary down")
            return await self._inner.consume_many(items)

        async def refund_many(
            self, items: Sequence[tuple[str, float, float, float]]
        ) -> list[RateLimitResult]:
            if self.fail:
                raise RuntimeError("async primary down")
            return await self._inner.refund_many(items)

    aprimary = _FlakyAsyncMulti()
    afblim = AsyncMultiRateLimiter(
        aprimary,
        [LimitRule("rpm", capacity=1.0, refill_rate=0.1)],
        fallback=AsyncMemoryBackend(),
        rejection_cache=True,
    )
    aprimary.fail = True
    assert (await afblim.allow("u")).allowed is True
    assert (await afblim.allow("u")).allowed is False
    aprimary.fail = False
    assert (await afblim.allow("u")).allowed is True
    assert (await afblim.consume("u", {"rpm": 2.0})).results["rpm"].remaining < 0.0
    assert (await afblim.reconcile("u", {"rpm": 2.0}, {"rpm": 2.0})).allowed is True
