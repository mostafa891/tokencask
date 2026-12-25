"""Comprehensive benchmarks: TokenCask vs `limits` vs `pyrate-limiter` + Redis Lua.

Run in release mode for accurate Rust numbers:
    maturin develop --release
    uv pip install limits pyrate-limiter
    uv run python benchmarks/bench_memory.py --million
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

from tokencask import LimitRule, MemoryBackend, MultiRateLimiter, RateLimiter


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _read_rss_mb() -> float:
    """Reads current process resident set size (RSS) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    import resource

    usage_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return usage_kb / (1024.0 * 1024.0)
    return usage_kb / 1024.0


def _make_pyrate_limiter(limit: int) -> tuple[Any, dict[str, Any]]:
    from pyrate_limiter import Duration, InMemoryBucket, Limiter, Rate

    bucket = InMemoryBucket([Rate(limit, Duration.MINUTE)])
    lim = Limiter(bucket)
    kwargs: dict[str, Any] = {"weight": 1}
    if "blocking" in inspect.signature(lim.try_acquire).parameters:
        kwargs["blocking"] = False
    return lim, kwargs


def _rss_worker(target: str, n_keys: int) -> None:
    keys = [f"bench:key:{i}" for i in range(n_keys)]
    base_rss = _read_rss_mb()

    if target == "tokencask":
        backend = MemoryBackend(max_keys=max(n_keys, 100_000))
        limiter = RateLimiter(backend, capacity=100.0, refill_rate=10.0, key_prefix="")
        for k in keys:
            limiter.allow(k, cost=1.0)
    elif target == "limits":
        from limits import RateLimitItemPerMinute
        from limits.storage import MemoryStorage
        from limits.strategies import FixedWindowRateLimiter

        lim = FixedWindowRateLimiter(MemoryStorage())
        item = RateLimitItemPerMinute(100)
        for k in keys:
            lim.hit(item, k)
    elif target == "pyrate_limiter":
        lim, kwargs = _make_pyrate_limiter(100)
        for k in keys:
            lim.try_acquire(k, **kwargs)
    else:
        raise ValueError(f"Unknown target: {target}")

    peak_rss = _read_rss_mb()
    print(f"{peak_rss:.2f},{max(0.0, peak_rss - base_rss):.2f}")


def _measure_rss_subprocess(target: str, n_keys: int) -> tuple[float, float]:
    out = subprocess.check_output(
        [sys.executable, __file__, "--rss-worker", target, str(n_keys)],
        text=True,
    ).strip()
    total_str, delta_str = out.split(",")
    return float(total_str), float(delta_str)


def _is_installed(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except ImportError:
        return False
    return True


def _bench_throughput(target: str, threads: int, ops_per_thread: int = 50_000) -> float:
    keys = [f"hot:{i & 1023}" for i in range(ops_per_thread)]
    barrier = Barrier(threads, timeout=30.0)

    if target == "tokencask":
        limiter = RateLimiter(
            MemoryBackend(max_keys=10_000),
            capacity=1_000_000.0,
            refill_rate=100_000.0,
        )

        def run_fn() -> None:
            barrier.wait()
            for k in keys:
                limiter.allow(k, cost=1.0)

    elif target == "limits":
        from limits import RateLimitItemPerMinute
        from limits.storage import MemoryStorage
        from limits.strategies import FixedWindowRateLimiter

        lim = FixedWindowRateLimiter(MemoryStorage())
        item = RateLimitItemPerMinute(1_000_000)

        def run_fn() -> None:
            barrier.wait()
            for k in keys:
                lim.hit(item, k)

    elif target == "pyrate_limiter":
        pyrate_lim, kwargs = _make_pyrate_limiter(1_000_000)

        def run_fn() -> None:
            barrier.wait()
            for k in keys:
                pyrate_lim.try_acquire(k, **kwargs)

    else:
        raise ValueError(f"Unknown target: {target}")

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for fut in [pool.submit(run_fn) for _ in range(threads)]:
            fut.result()
    elapsed = time.perf_counter() - start
    return (threads * ops_per_thread) / elapsed


def _percentile(sorted_vals: list[float], pct: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(pct * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _bench_eviction_latency(
    target: str, max_keys: int = 100_000, churn_ops: int = 25_000
) -> dict[str, float]:
    prefill = [f"pre:{i}" for i in range(max_keys)]
    churn = [f"churn:{i}" for i in range(churn_ops)]
    latencies_us: list[float] = []

    if target == "tokencask":
        limiter = RateLimiter(MemoryBackend(max_keys=max_keys), capacity=10.0, refill_rate=1.0)
        for k in prefill:
            limiter.allow(k, cost=1.0)
        for k in churn:
            t0 = time.perf_counter_ns()
            limiter.allow(k, cost=1.0)
            latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
    elif target == "limits":
        from limits import RateLimitItemPerMinute
        from limits.storage import MemoryStorage
        from limits.strategies import FixedWindowRateLimiter

        lim = FixedWindowRateLimiter(MemoryStorage())
        item = RateLimitItemPerMinute(10)
        for k in prefill:
            lim.hit(item, k)
        for k in churn:
            t0 = time.perf_counter_ns()
            lim.hit(item, k)
            latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
    elif target == "pyrate_limiter":
        pyrate_lim, kwargs = _make_pyrate_limiter(10)
        for k in prefill:
            pyrate_lim.try_acquire(k, **kwargs)
        for k in churn:
            t0 = time.perf_counter_ns()
            pyrate_lim.try_acquire(k, **kwargs)
            latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
    else:
        raise ValueError(f"Unknown target: {target}")

    latencies_us.sort()
    return {
        "p50": _percentile(latencies_us, 0.50),
        "p95": _percentile(latencies_us, 0.95),
        "p99": _percentile(latencies_us, 0.99),
    }


def _bench_redis_lua() -> None:
    if not _is_installed("redis"):
        print("\n## 4. Redis Atomic Lua Benchmark\n- Skipped (`redis` package not installed).")
        return

    import redis
    from redis.exceptions import RedisError

    from tokencask import RedisBackend

    prefix = f"bench_redis:{uuid.uuid4().hex[:8]}:"
    client = redis.Redis(
        host="127.0.0.1",
        port=6379,
        db=15,
        socket_timeout=2.0,
        socket_connect_timeout=0.5,
    )
    try:
        client.ping()
    except (OSError, RedisError):
        print("\n## 4. Redis Atomic Lua Benchmark\n- Skipped (local Redis not reachable on 127.0.0.1:6379).")
        client.close()
        return

    try:
        limiter = RateLimiter(
            RedisBackend(client),
            capacity=1_000_000.0,
            refill_rate=100_000.0,
            key_prefix=prefix,
        )
        # Warm up script SHA1 cache.
        limiter.allow("warmup", cost=1.0)

        latencies_us: list[float] = []
        n_lat = 2_000
        for i in range(n_lat):
            t0 = time.perf_counter_ns()
            limiter.allow(f"lat:{i & 63}", cost=1.0)
            latencies_us.append((time.perf_counter_ns() - t0) / 1000.0)
        latencies_us.sort()

        print("\n## 4. Distributed Redis Atomic Lua Benchmark (127.0.0.1:6379)")
        print(
            f"- Latency (2k calls) -> p50: {_percentile(latencies_us, 0.50):.1f} µs | "
            f"p95: {_percentile(latencies_us, 0.95):.1f} µs | "
            f"p99: {_percentile(latencies_us, 0.99):.1f} µs"
        )

        for threads, per_thread in ((1, 5_000), (8, 2_500)):
            barrier = Barrier(threads, timeout=15.0)
            keys = [f"t:{i & 63}" for i in range(per_thread)]

            def run_redis(b: Barrier = barrier, ks: list[str] = keys) -> None:
                b.wait()
                for k in ks:
                    limiter.allow(k, cost=1.0)

            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=threads) as pool:
                for fut in [pool.submit(run_redis) for _ in range(threads)]:
                    fut.result()
            ops_sec = (threads * per_thread) / (time.perf_counter() - start)
            print(f"- {threads:2d} threads -> {ops_sec:,.0f} ops/s")
    finally:
        keys_to_del = list(client.scan_iter(match=f"{prefix}*"))
        if keys_to_del:
            client.delete(*keys_to_del)
        client.close()


def _bench_v020_features() -> None:
    print("\n## 5. v0.2.0 Features Benchmark")
    # 5A. Rust Atomic Multi-Limit (RPM + TPM, 2 rules)
    rules = [
        LimitRule(name="rpm", capacity=1_000_000.0, refill_rate=100_000.0, default_cost=1.0),
        LimitRule(name="tpm", capacity=100_000_000.0, refill_rate=10_000_000.0, default_cost=100.0),
    ]
    multi = MultiRateLimiter(MemoryBackend(max_keys=20_000), rules)
    lat_us: list[float] = []
    for i in range(20_000):
        t0 = time.perf_counter_ns()
        multi.allow(f"m:{i & 1023}")
        lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
    lat_us.sort()
    print(
        f"- Rust Multi-Limit (RPM+TPM, 20k ops) -> p50: {_percentile(lat_us, 0.50):.2f} µs | "
        f"p95: {_percentile(lat_us, 0.95):.2f} µs | p99: {_percentile(lat_us, 0.99):.2f} µs"
    )

    for threads, per_thread in ((1, 25_000), (8, 25_000)):
        barrier = Barrier(threads, timeout=30.0)
        keys = [f"mt:{i & 1023}" for i in range(per_thread)]

        def run_multi(b: Barrier = barrier, ks: list[str] = keys) -> None:
            b.wait()
            for k in ks:
                multi.allow(k)

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for fut in [pool.submit(run_multi) for _ in range(threads)]:
                fut.result()
        ops_sec = (threads * per_thread) / (time.perf_counter() - start)
        print(f"- Rust Multi-Limit ({threads:2d} threads) -> {ops_sec:,.0f} ops/s")

    # 5B. Redis Flood Short-Circuit (rejection_cache=True vs False)
    if not _is_installed("redis"):
        print("- Redis Flood Short-Circuit -> Skipped (`redis` package not installed).")
        return

    import redis
    from redis.exceptions import RedisError

    from tokencask import RedisBackend

    prefix = f"bench_neg:{uuid.uuid4().hex[:8]}:"
    client = redis.Redis(
        host="127.0.0.1",
        port=6379,
        db=15,
        socket_timeout=2.0,
        socket_connect_timeout=0.5,
    )
    try:
        client.ping()
    except (OSError, RedisError):
        print("- Redis Flood Short-Circuit -> Skipped (local Redis not reachable on 127.0.0.1:6379).")
        client.close()
        return

    try:
        n_flood = 2_000
        backend = RedisBackend(client)
        results: dict[str, tuple[float, float, float, float]] = {}
        for label, use_cache in (("without rejection_cache", False), ("with rejection_cache=True", True)):
            lim = RateLimiter(
                backend,
                capacity=1.0,
                refill_rate=0.01,
                key_prefix=f"{prefix}{int(use_cache)}:",
                rejection_cache=use_cache,
                rejection_cache_max_ttl=5.0,
            )
            # Exhaust key first so all n_flood requests are rejections.
            lim.allow("flood", cost=1.0)
            samples: list[float] = []
            start = time.perf_counter()
            for _ in range(n_flood):
                t0 = time.perf_counter_ns()
                lim.allow("flood", cost=1.0)
                samples.append((time.perf_counter_ns() - t0) / 1000.0)
            ops_sec = n_flood / (time.perf_counter() - start)
            samples.sort()
            p50 = _percentile(samples, 0.50)
            p95 = _percentile(samples, 0.95)
            p99 = _percentile(samples, 0.99)
            results[label] = (ops_sec, p50, p95, p99)
            print(
                f"- Redis Flood {label:25s} -> {ops_sec:,.0f} ops/s | "
                f"p50: {p50:.2f} µs | p95: {p95:.2f} µs | p99: {p99:.2f} µs"
            )
        uncached_ops = results["without rejection_cache"][0]
        cached_ops = results["with rejection_cache=True"][0]
        if uncached_ops > 0.0:
            print(f"- Local Rejection Cache speedup -> {cached_ops / uncached_ops:.1f}x faster")
    finally:
        keys_to_del = list(client.scan_iter(match=f"{prefix}*"))
        if keys_to_del:
            client.delete(*keys_to_del)
        client.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark TokenCask vs Python limiters")
    parser.add_argument("--million", action="store_true", help="Include 1,000,000-key RSS test")
    parser.add_argument("--rss-worker", nargs=2, metavar=("TARGET", "KEYS"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.rss_worker:
        target, n_str = args.rss_worker
        _rss_worker(target, int(n_str))
        return

    print("## Environment & Methodology")
    print(f"- CPU      : {_cpu_model()} ({os.cpu_count()} logical cores)")
    print(f"- OS/Python: {platform.system()} {platform.release()} / Python {platform.python_version()}")
    print("- Mode     : TokenCask Cost-Based Token Bucket (Rust --release) vs FixedWindow/Bucket")

    targets = ["tokencask"]
    for pkg in ("limits", "pyrate_limiter"):
        if _is_installed(pkg):
            targets.append(pkg)
        else:
            print(f"- Note     : `{pkg}` not installed (skipping).")

    print("\n## 1. Memory Footprint (Isolated Subprocess RSS)")
    key_counts = [100_000, 1_000_000] if args.million else [100_000]
    rss_results: dict[tuple[int, str], tuple[float, float]] = {}
    for n_keys in key_counts:
        parts: list[str] = []
        for tgt in targets:
            total_mb, delta_mb = _measure_rss_subprocess(tgt, n_keys)
            rss_results[(n_keys, tgt)] = (total_mb, delta_mb)
            parts.append(f"{tgt}: {delta_mb:.1f} MiB (total {total_mb:.1f} MiB)")
        print(f"- {n_keys:,} keys -> " + " | ".join(parts))

    print("\n## 2. Multi-Threaded Throughput (ops/sec, 50k ops/thread)")
    tp_results: dict[tuple[int, str], float] = {}
    for threads in (1, 4, 8, 16):
        parts = []
        for tgt in targets:
            ops = _bench_throughput(tgt, threads)
            tp_results[(threads, tgt)] = ops
            parts.append(f"{tgt}: {ops:,.0f} ops/s")
        print(f"- {threads:2d} threads -> " + " | ".join(parts))

    print("\n## 3. Tail Latency Under 100k Prefilled + 25k Churn Keys")
    lat_results: dict[str, dict[str, float]] = {}
    for tgt in targets:
        lat = _bench_eviction_latency(tgt)
        lat_results[tgt] = lat
        print(
            f"- {tgt:14s} -> p50: {lat['p50']:.2f} µs | "
            f"p95: {lat['p95']:.2f} µs | p99: {lat['p99']:.2f} µs"
        )

    _bench_redis_lua()
    _bench_v020_features()

    print("\n## Markdown Table (Ready for README.md)")
    header = "| Metric | " + " | ".join(f"`{t}`" for t in targets) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in targets) + " |"
    print(header)
    print(sep)
    for n_keys in key_counts:
        label = "100k" if n_keys == 100_000 else "1M"
        vals = " | ".join(f"{rss_results[(n_keys, t)][1]:.1f} MiB" for t in targets)
        print(f"| **Memory ({label} keys RSS delta)** | {vals} |")
    for threads in (1, 16):
        vals = " | ".join(f"{tp_results[(threads, t)]:,.0f} ops/s" for t in targets)
        print(f"| **{threads}-Thread Throughput** | {vals} |")
    vals = " | ".join(
        f"{lat_results[t]['p50']:.2f} / {lat_results[t]['p95']:.2f} / {lat_results[t]['p99']:.2f} µs"
        for t in targets
    )
    print(f"| **Latency p50 / p95 / p99** | {vals} |")


if __name__ == "__main__":
    main()
