"""Tests for Phase 3A: multi-limit models, protocols, Rust multi-bucket engine & memory backends."""

from __future__ import annotations

import asyncio
import math
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tokencask import (
    AsyncMemoryBackend,
    AsyncMultiBackend,
    CostExceedsCapacityError,
    LimitRule,
    MemoryBackend,
    MultiLimitResult,
    SyncMultiBackend,
)


def test_models_and_multi_protocols() -> None:
    rule = LimitRule(name="tpm", capacity=1000, refill_rate=100, default_cost=10, max_debt=200)
    assert rule.capacity == 1000.0
    assert rule.refill_rate == 100.0
    assert rule.default_cost == 10.0
    assert rule.max_debt == 200.0

    with pytest.raises(TypeError):
        LimitRule(name=123, capacity=10.0, refill_rate=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LimitRule(name="", capacity=10.0, refill_rate=1.0)
    with pytest.raises(CostExceedsCapacityError):
        LimitRule(name="bad", capacity=5.0, refill_rate=1.0, default_cost=6.0)
    with pytest.raises(ValueError):
        LimitRule(name="bad", capacity=5.0, refill_rate=1.0, max_debt=-1.0)

    multi_res = MultiLimitResult(
        allowed=False,
        results={},
        retry_after=1.5,
        reset_after=3.0,
        blocking_rule="tpm",
    )
    assert multi_res.blocking_rule == "tpm"
    assert isinstance(MemoryBackend(), SyncMultiBackend)
    assert isinstance(AsyncMemoryBackend(), AsyncMultiBackend)


def test_allow_many_all_or_nothing_atomicity_and_mixed_peek() -> None:
    backend = MemoryBackend()
    assert backend.allow_many([]) == []
    assert backend.consume_many([]) == []
    assert backend.refund_many([]) == []

    # Seed TPM bucket so only 50 tokens remain; RPM is fresh (capacity 10).
    init = backend.allow_many(
        [
            ("u:rpm", 10.0, 1e-6, 0.0),  # peek -> unseen, must NOT be inserted
            ("u:tpm", 100.0, 1e-6, 50.0),
        ]
    )
    assert init[0].allowed is True
    assert init[1].allowed is True
    assert backend.len() == 1

    # Now RPM passes (cost=1 <= 10) while TPM fails (cost=80 > 50).
    # NEITHER bucket may be mutated AND unseen RPM bucket must NOT be inserted (zero pollution).
    denied = backend.allow_many(
        [
            ("u:rpm", 10.0, 1e-6, 1.0),
            ("u:tpm", 100.0, 1e-6, 80.0),
        ]
    )
    assert denied[0].allowed is True
    assert denied[0].remaining == pytest.approx(10.0, abs=1e-3)
    assert denied[1].allowed is False
    assert denied[1].remaining == pytest.approx(50.0, abs=1e-3)
    assert denied[1].retry_after > 0.0
    assert backend.len() == 1

    # Verify RPM is still completely untouched (full 10.0) and TPM is still 50.0.
    peek = backend.allow_many(
        [
            ("u:rpm", 10.0, 1e-6, 0.0),
            ("u:tpm", 100.0, 1e-6, 0.0),
        ]
    )
    assert peek[0].remaining == pytest.approx(10.0, abs=1e-3)
    assert peek[1].remaining == pytest.approx(50.0, abs=1e-3)

    # Request fitting both deducts both atomically.
    ok = backend.allow_many(
        [
            ("u:rpm", 10.0, 1e-6, 1.0),
            ("u:tpm", 100.0, 1e-6, 40.0),
        ]
    )
    assert ok[0].allowed is True
    assert ok[0].remaining == pytest.approx(9.0, abs=1e-3)
    assert ok[1].allowed is True
    assert ok[1].remaining == pytest.approx(10.0, abs=1e-3)


def test_multi_validation_duplicate_keys_and_cost_exceeds_capacity() -> None:
    backend = MemoryBackend()

    with pytest.raises(ValueError, match="duplicate key"):
        backend.allow_many(
            [
                ("dup", 10.0, 1.0, 1.0),
                ("dup", 10.0, 1.0, 1.0),
            ]
        )
    assert backend.len() == 0

    # cost > capacity on item #2 must NOT mutate item #1.
    with pytest.raises(CostExceedsCapacityError):
        backend.allow_many(
            [
                ("first", 10.0, 1e-6, 1.0),
                ("second", 5.0, 1e-6, 6.0),
            ]
        )
    assert backend.len() == 0

    with pytest.raises(TypeError):
        backend.allow_many([(123, 10.0, 1.0, 1.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        backend.allow_many([("", 10.0, 1.0, 1.0)])
    with pytest.raises(ValueError):
        backend.allow_many([("k", 10.0, math.nan, 1.0)])
    with pytest.raises(ValueError):
        backend.consume_many([("k", 10.0, 1.0, 1.0, -5.0)])
    with pytest.raises(ValueError):
        backend.refund_many([("k", 10.0, 1.0, -1.0)])


def test_consume_many_and_refund_many() -> None:
    backend = MemoryBackend()

    consumed = backend.consume_many(
        [
            ("c:rpm", 10.0, 1e-6, 10.0, 0.0),  # max_debt=0 -> normalizes -0.0 to +0.0
            ("c:tpm", 100.0, 1e-6, 150.0, 30.0),  # clamped at -30.0
            ("c:peek", 50.0, 1e-6, 0.0, None),  # zero-cost peek -> not inserted
        ]
    )
    assert consumed[0].remaining == 0.0
    assert not math.copysign(1.0, consumed[0].remaining) < 0.0
    assert consumed[1].remaining == pytest.approx(-30.0, abs=1e-3)
    assert consumed[2].remaining == 50.0
    assert backend.len() == 2

    # Refund existing + unseen key: unseen must NOT be inserted, existing capped at capacity.
    refunded = backend.refund_many(
        [
            ("c:rpm", 10.0, 1e-6, 50.0),
            ("c:tpm", 100.0, 1e-6, 40.0),
            ("c:ghost", 10.0, 1e-6, 5.0),
        ]
    )
    assert refunded[0].remaining == pytest.approx(10.0, abs=1e-3)
    assert refunded[1].remaining == pytest.approx(10.0, abs=1e-3)
    assert refunded[2].remaining == 10.0
    assert backend.len() == 2


def test_64_threads_opposite_order_deadlock_free_and_atomic() -> None:
    backend = MemoryBackend()
    workers = 64
    barrier = Barrier(workers)

    def worker(idx: int) -> bool:
        barrier.wait()
        if idx % 2 == 0:
            items = [
                ("shared:rpm", 20.0, 1e-9, 1.0),
                ("shared:tpm", 1500.0, 1e-9, 100.0),
            ]
        else:
            items = [
                ("shared:tpm", 1500.0, 1e-9, 100.0),
                ("shared:rpm", 20.0, 1e-9, 1.0),
            ]
        res = backend.allow_many(items)
        return all(r.allowed for r in res)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(worker, range(workers)))

    assert sum(outcomes) == 15
    remaining = backend.allow_many(
        [
            ("shared:rpm", 20.0, 1e-9, 0.0),
            ("shared:tpm", 1500.0, 1e-9, 0.0),
        ]
    )
    # Exactly 15 requests consumed both -> RPM must be 5.0, TPM must be 0.0.
    assert remaining[0].remaining == pytest.approx(5.0, abs=1e-3)
    assert remaining[1].remaining == pytest.approx(0.0, abs=1e-3)


@pytest.mark.asyncio
async def test_async_memory_backend_multi_methods() -> None:
    backend = AsyncMemoryBackend()
    results = await asyncio.gather(
        *[
            backend.allow_many(
                [
                    ("a:rpm", 10.0, 1e-9, 1.0),
                    ("a:tpm", 500.0, 1e-9, 100.0),
                ]
            )
            for _ in range(12)
        ]
    )
    assert sum(1 for res in results if all(r.allowed for r in res)) == 5

    peek = await backend.allow_many(
        [
            ("a:rpm", 10.0, 1e-9, 0.0),
            ("a:tpm", 500.0, 1e-9, 0.0),
        ]
    )
    assert peek[0].remaining == pytest.approx(5.0, abs=1e-3)
    assert peek[1].remaining == pytest.approx(0.0, abs=1e-3)

    await backend.consume_many([("a:rpm", 10.0, 1e-9, 10.0, 2.0)])
    refunded = await backend.refund_many([("a:rpm", 10.0, 1e-9, 5.0)])
    assert refunded[0].remaining == pytest.approx(3.0, abs=1e-3)


def test_allow_many_peek_on_indebted_bucket() -> None:
    backend = MemoryBackend()
    backend.consume_many([("debt:tpm", 100.0, 1e-6, 150.0, 100.0)])

    # Pure dry-run peek on indebted bucket must return allowed=True, retry_after=0.
    pure = backend.allow_many([("debt:tpm", 100.0, 1e-6, 0.0)])
    assert pure[0].allowed is True
    assert pure[0].remaining == pytest.approx(-50.0, abs=1e-3)
    assert pure[0].retry_after == 0.0

    # Mixed peek on indebted bucket must NOT block other healthy rules.
    mixed = backend.allow_many(
        [
            ("debt:rpm", 10.0, 1e-6, 1.0),
            ("debt:tpm", 100.0, 1e-6, 0.0),
        ]
    )
    assert mixed[0].allowed is True
    assert mixed[0].remaining == pytest.approx(9.0, abs=1e-3)
    assert mixed[1].allowed is True
    assert mixed[1].remaining == pytest.approx(-50.0, abs=1e-3)
