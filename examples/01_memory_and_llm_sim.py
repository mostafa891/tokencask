"""Simulator 01: Rust In-Memory Token Bucket + LLM TokenBudget & Streaming Reconciliation.

Run:
    uv run python examples/01_memory_and_llm_sim.py
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from tokencask import MemoryBackend, RateLimiter
from tokencask.adapters import RateLimitExceededError, token_budget, track_stream


def main() -> None:
    print("=== 1) Basic Burst, Reject & Refill ===")
    limiter = RateLimiter(MemoryBackend(), capacity=10.0, refill_rate=5.0)
    for i in range(1, 5):
        res = limiter.allow("user:demo", cost=3.0)
        print(
            f"Req {i}: allowed={res.allowed}, remaining={res.remaining:.2f}, "
            f"retry_after={res.retry_after:.2f}s"
        )

    print("Sleeping 0.6s to refill (+3 tokens)...")
    time.sleep(0.6)
    after_sleep = limiter.allow("user:demo", cost=3.0)
    print(f"After sleep: allowed={after_sleep.allowed}, remaining={after_sleep.remaining:.2f}\n")

    print("=== 2) LLM Reserve -> Reconcile & Error Refund ===")
    llm_limiter = RateLimiter(MemoryBackend(), capacity=100.0, refill_rate=2.0, max_debt=25.0)

    # Reserve only prompt_tokens (30), actual ends up 45 -> deducts extra 15 cleanly.
    with token_budget(llm_limiter, "org:ai", estimated=30.0) as budget:
        print(f"Reserved 30 tokens -> remaining={budget.reservation.remaining:.1f}")  # type: ignore[union-attr]
        budget.record_actual(45.0)
    print(f"After actual=45 reconcile -> remaining={llm_limiter.allow('org:ai', cost=0).remaining:.1f}")

    # Simulated upstream 502 error automatically refunds the reserved 20 tokens.
    try:
        with token_budget(llm_limiter, "org:ai", estimated=20.0):
            raise RuntimeError("Upstream LLM 502")
    except RuntimeError as err:
        print(f"Caught ({err}) -> auto-refunded remaining={llm_limiter.allow('org:ai', cost=0).remaining:.1f}")

    # Denied reservation raises RateLimitExceededError with full RateLimitResult.
    try:
        with token_budget(llm_limiter, "org:ai", estimated=80.0):
            pass
    except RateLimitExceededError as exc:
        print(f"Denied 80 tokens -> retry_after={exc.result.retry_after:.2f}s\n")

    print("=== 3) Streaming LLM Chunk Wrapper ===")

    def mock_openai_stream() -> Iterator[Any]:
        for word in ("Hello", " from", " TokenCask!"):
            yield SimpleNamespace(delta=word, usage=None)
        yield SimpleNamespace(delta="", usage=SimpleNamespace(total_tokens=18))

    out = [
        chunk.delta
        for chunk in track_stream(
            llm_limiter, "org:stream", mock_openai_stream(), estimated=50.0
        )
    ]
    print("Stream output:", "".join(out))
    print(
        f"Final balance after stream (estimated=50, actual=18): "
        f"{llm_limiter.allow('org:stream', cost=0).remaining:.1f}/100"
    )


if __name__ == "__main__":
    main()
