"""Simulator 02: Redis / Valkey Atomic Lua Backend + Automatic Rust Fallback.

Requires local Redis on 127.0.0.1:6379 (`docker start tg-redis`).
Run:
    uv run python examples/02_redis_fallback_sim.py
"""

from __future__ import annotations

import uuid

import redis

from tokencask import MemoryBackend, RateLimiter, RedisBackend


def main() -> None:
    prefix = f"sim_redis:{uuid.uuid4().hex[:8]}:"
    client = redis.Redis(
        host="127.0.0.1",
        port=6379,
        db=15,
        socket_timeout=0.05,
        socket_connect_timeout=0.05,
    )

    try:
        client.ping()
        limiter = RateLimiter(
            backend=RedisBackend(client),
            capacity=20.0,
            refill_rate=2.0,
            fallback=MemoryBackend(),
            key_prefix=prefix,
        )
        print("=== 1) Normal Redis Atomic Lua Execution ===")
        r1 = limiter.allow("tenant:1", cost=7.0)
        r2 = limiter.reconcile("tenant:1", estimated=7.0, actual=3.0)
        print(f"After allow(7)     : allowed={r1.allowed}, remaining={r1.remaining:.2f}")
        print(f"After reconcile(3) : allowed={r2.allowed}, remaining={r2.remaining:.2f}")
        print(f"Redis key TTL (ms) : {client.pttl(f'{prefix}tenant:1')} ms\n")
    finally:
        keys = list(client.scan_iter(match=f"{prefix}*"))
        if keys:
            client.delete(*keys)
        client.close()

    print("=== 2) Simulated Redis Outage -> Automatic Rust Fallback ===")
    dead_client = redis.Redis(
        host="127.0.0.1",
        port=6399,  # Unreachable port
        socket_timeout=0.05,
        socket_connect_timeout=0.05,
    )
    try:
        resilient_limiter = RateLimiter(
            backend=RedisBackend(dead_client),
            capacity=10.0,
            refill_rate=1.0,
            fallback=MemoryBackend(),
            fail_open=True,
            key_prefix=prefix,
        )
        for idx in range(1, 4):
            res = resilient_limiter.allow("tenant:outage", cost=4.0)
            print(f"Outage req {idx}: allowed={res.allowed}, remaining={res.remaining:.2f}")
    finally:
        dead_client.close()


if __name__ == "__main__":
    main()
