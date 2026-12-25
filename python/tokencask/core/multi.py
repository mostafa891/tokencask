"""Atomic multi-limit rate limiters (e.g., RPM + TPM) with hash-tagged keys and resilience."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence

from tokencask._tokencask import RustRejectionCache
from tokencask.core.limiter import (
    _MAX_REJECTION_TTL,
    _MIN_ACQUIRE_SLEEP,
    _VALIDATION_ERRORS,
    _is_finite_real,
)
from tokencask.core.models import (
    LimitRule,
    MultiLimitResult,
    RateLimitResult,
    RateLimitTimeoutError,
    ensure_finite_number,
    validate_key_config,
    validate_params,
)
from tokencask.core.protocol import AsyncMultiBackend, SyncMultiBackend

logger = logging.getLogger("tokencask")
_INF = math.inf


def _safe_rule_suffix(name: str) -> str:
    encoded = name.encode("utf-8")
    if len(encoded) <= 32 and "{" not in name and "}" not in name and ":" not in name:
        return name
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"r:{digest}"


class _BaseMultiLimiter:
    """Shared rule validation, hash-tag key generation, caching, and resilience helpers."""

    def __init__(
        self,
        rules: Sequence[LimitRule],
        *,
        fail_open: bool = True,
        key_prefix: str = "tg:",
        max_key_length: int = 256,
        rejection_cache: bool = False,
        rejection_cache_max_keys: int = 10_000,
        rejection_cache_max_ttl: float = 5.0,
    ) -> None:
        if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
            raise TypeError("rules must be a non-empty sequence of LimitRule")
        if not rules:
            raise ValueError("rules must not be empty")

        seen_names: set[str] = set()
        rule_tuple: list[LimitRule] = []
        suffixes: list[str] = []
        seen_suffixes: set[str] = set()
        for rule in rules:
            if not isinstance(rule, LimitRule):
                raise TypeError("every rule must be a LimitRule instance")
            if rule.name in seen_names:
                raise ValueError(f"duplicate rule name: {rule.name!r}")
            seen_names.add(rule.name)
            suffix = _safe_rule_suffix(rule.name)
            if suffix in seen_suffixes:
                suffix = f"r:{hashlib.sha256(rule.name.encode('utf-8')).hexdigest()}"
            seen_suffixes.add(suffix)
            rule_tuple.append(rule)
            suffixes.append(suffix)

        longest_suffix = max(len(s.encode("utf-8")) for s in suffixes)
        validate_key_config(key_prefix, max_key_length, length_name="max_key_length")
        if "{" in key_prefix or "}" in key_prefix:
            raise ValueError("key_prefix must not contain '{' or '}'")
        min_multi_len = len(key_prefix.encode("utf-8")) + 74 + longest_suffix
        if max_key_length < min_multi_len:
            raise ValueError(
                f"max_key_length must be >= {min_multi_len} for hash-tagged multi-limit keys"
            )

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

        self.rules: tuple[LimitRule, ...] = tuple(rule_tuple)
        self._rule_map: dict[str, LimitRule] = {r.name: r for r in self.rules}
        self._rule_names: tuple[str, ...] = tuple(r.name for r in self.rules)
        self._default_costs: tuple[float, ...] = tuple(r.default_cost for r in self.rules)
        self._rule_caps_rates: tuple[tuple[float, float], ...] = tuple(
            (r.capacity, r.refill_rate) for r in self.rules
        )
        self._suffixes: tuple[str, ...] = tuple(suffixes)
        self._longest_suffix_bytes = longest_suffix
        self._prefix_bytes = len(key_prefix.encode("utf-8"))
        self._fast_tag_char_limit = max(
            0, (max_key_length - self._prefix_bytes - 3 - longest_suffix) // 4
        )
        self.fail_open = fail_open
        self.key_prefix = key_prefix
        self.max_key_length = max_key_length
        self._rejection_cache: RustRejectionCache | None = (
            RustRejectionCache(rejection_cache_max_keys, ttl_val) if rejection_cache else None
        )

    def clear_rejection_cache(self) -> None:
        """Clears all locally cached rejections (no-op when disabled)."""
        if self._rejection_cache is not None:
            self._rejection_cache.clear()

    def _build_rule_keys(self, key: str) -> tuple[str, list[str]]:
        if (
            type(key) is str
            and key
            and len(key) <= self._fast_tag_char_limit
            and "{" not in key
            and "}" not in key
        ):
            base = f"{self.key_prefix}{{{key}}}:"
            return key, [base + suffix for suffix in self._suffixes]
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        if not key:
            raise ValueError("key must not be empty")

        # `{tag}:suffix` adds 3 framing bytes around tag.
        can_use_raw = (
            "{" not in key
            and "}" not in key
            and (self._prefix_bytes + len(key.encode("utf-8")) + 3 + self._longest_suffix_bytes)
            <= self.max_key_length
        )
        if can_use_raw:
            safe_tag = key
        else:
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            safe_tag = f"sha256:{digest}"

        base = f"{self.key_prefix}{{{safe_tag}}}:"
        return safe_tag, [base + suffix for suffix in self._suffixes]

    def _resolve_allow_costs(self, costs: Mapping[str, float] | None) -> Sequence[float]:
        if costs is None:
            return self._default_costs
        if not isinstance(costs, Mapping):
            raise TypeError("costs must be a mapping or None")
        for name in costs:
            if name not in self._rule_map:
                raise ValueError(f"unknown limit rule: {name!r}")
        resolved: list[float] = []
        for rule in self.rules:
            cost = costs.get(rule.name, rule.default_cost)
            validate_params(rule.capacity, rule.refill_rate, cost, allow_exceed=False)
            resolved.append(float(cost))
        return resolved

    def _resolve_explicit_amounts(
        self, amounts: Mapping[str, float], *, param_name: str
    ) -> list[float]:
        if not isinstance(amounts, Mapping):
            raise TypeError(f"{param_name} must be a mapping")
        for name in amounts:
            if name not in self._rule_map:
                raise ValueError(f"unknown limit rule: {name!r}")
        resolved: list[float] = []
        for rule in self.rules:
            amt = amounts.get(rule.name, 0.0)
            validate_params(
                rule.capacity,
                rule.refill_rate,
                amt,
                allow_exceed=True,
                max_debt=rule.max_debt,
                cost_name=param_name,
            )
            resolved.append(float(amt))
        return resolved

    def _validate_reconcile_maps(
        self,
        estimated: Mapping[str, float],
        actual: Mapping[str, float],
    ) -> tuple[dict[str, float], dict[str, float]]:
        if not isinstance(estimated, Mapping):
            raise TypeError("estimated must be a mapping")
        if not isinstance(actual, Mapping):
            raise TypeError("actual must be a mapping")
        for name in estimated:
            if name not in self._rule_map:
                raise ValueError(f"unknown limit rule: {name!r}")
        for name in actual:
            if name not in self._rule_map:
                raise ValueError(f"unknown limit rule: {name!r}")

        refunds: dict[str, float] = {}
        consumes: dict[str, float] = {}
        for name in set(estimated) | set(actual):
            est = ensure_finite_number(estimated.get(name, 0.0), "estimated")
            if est < 0.0:
                raise ValueError("estimated must be >= 0")
            act = ensure_finite_number(actual.get(name, 0.0), "actual")
            if act < 0.0:
                raise ValueError("actual must be >= 0")
            if act < est:
                refunds[name] = est - act
            elif act > est:
                consumes[name] = act - est
        return refunds, consumes

    def _aggregate_results(self, raw_results: Sequence[RateLimitResult]) -> MultiLimitResult:
        names = self._rule_names
        if len(raw_results) != len(names):
            raise ValueError(
                f"backend returned {len(raw_results)} results for {len(names)} rules"
            )
        results_map: dict[str, RateLimitResult] = {}
        allowed = True
        reset_after = 0.0
        blocking_name: str | None = None
        max_retry = -1.0

        for name, res in zip(names, raw_results):
            results_map[name] = res
            rst = res.reset_after
            if (
                (type(rst) is float and -_INF < rst < _INF) or _is_finite_real(rst)
            ) and rst > reset_after:
                reset_after = float(rst)
            if not res.allowed:
                allowed = False
                if blocking_name is None:
                    blocking_name = name
                rtr = res.retry_after
                if (
                    (type(rtr) is float and -_INF < rtr < _INF) or _is_finite_real(rtr)
                ) and rtr > max_retry:
                    max_retry = float(rtr)
                    blocking_name = name

        if allowed:
            return MultiLimitResult(
                allowed=True,
                results=results_map,
                retry_after=0.0,
                reset_after=reset_after,
                blocking_rule=None,
            )
        return MultiLimitResult(
            allowed=False,
            results=results_map,
            retry_after=max(0.0, max_retry),
            reset_after=reset_after,
            blocking_rule=blocking_name,
        )

    def _fail_open_results(self) -> list[RateLimitResult]:
        return [
            RateLimitResult(
                allowed=True,
                limit=rule.capacity,
                remaining=rule.capacity,
                retry_after=0.0,
                reset_after=0.0,
            )
            for rule in self.rules
        ]

    def _check_rejection_cache(
        self, rule_keys: Sequence[str], costs: Sequence[float]
    ) -> MultiLimitResult | None:
        """Short-circuits when any rule hits the negative cache.

        Non-blocking rules carry synthetic full-capacity placeholder results to avoid backend I/O.
        """
        if self._rejection_cache is None:
            return None
        cached_hits: dict[str, RateLimitResult] = {}
        for rule, rkey, cost in zip(self.rules, rule_keys, costs):
            if cost == 0.0:
                continue
            hit = self._rejection_cache.check(rkey, cost)
            if hit is not None:
                cached_hits[rule.name] = RateLimitResult(
                    allowed=False,
                    limit=rule.capacity,
                    remaining=hit[0],
                    retry_after=hit[1],
                    reset_after=hit[2],
                )
        if not cached_hits:
            return None

        synthetic: list[RateLimitResult] = []
        for rule in self.rules:
            cached_res = cached_hits.get(rule.name)
            if cached_res is not None:
                synthetic.append(cached_res)
            else:
                synthetic.append(
                    RateLimitResult(
                        allowed=True,
                        limit=rule.capacity,
                        remaining=rule.capacity,
                        retry_after=0.0,
                        reset_after=0.0,
                    )
                )
        return self._aggregate_results(synthetic)

    def _record_rejections(
        self,
        rule_keys: Sequence[str],
        costs: Sequence[float],
        raw_results: Sequence[RateLimitResult],
        *,
        expected_epoch: int | None,
        elapsed_rtt: float,
    ) -> None:
        if self._rejection_cache is None:
            return
        rtt = max(0.0, elapsed_rtt)
        for rule, rkey, cost, res in zip(self.rules, rule_keys, costs, raw_results):
            if res.allowed or cost <= 0.0:
                continue
            if not (
                _is_finite_real(res.retry_after)
                and res.retry_after > 0.0
                and _is_finite_real(res.remaining)
                and _is_finite_real(res.reset_after)
            ):
                continue
            effective_retry = float(res.retry_after) - rtt
            if effective_retry <= 0.0:
                continue
            self._rejection_cache.record(
                rkey,
                cost,
                rule.capacity,
                float(res.remaining),
                rule.refill_rate,
                effective_retry,
                max(0.0, float(res.reset_after) - rtt),
                expected_epoch=expected_epoch,
            )

    def _invalidate_rejections(
        self, rule_keys: Sequence[str], amounts: Sequence[float]
    ) -> None:
        if self._rejection_cache is None:
            return
        for rkey, amt in zip(rule_keys, amounts):
            if amt > 0.0:
                self._rejection_cache.invalidate(rkey)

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
        multi_res: MultiLimitResult,
        deadline: float | None,
        jitter: float,
    ) -> float:
        retry_after = ensure_finite_number(multi_res.retry_after, "retry_after")
        wait_s = max(0.0, retry_after)
        if deadline is not None:
            remaining_budget = deadline - time.monotonic()
            if remaining_budget <= 0.0 or wait_s > remaining_budget:
                safe_tag, _ = self._build_rule_keys(key)
                blocking = (
                    multi_res.results.get(multi_res.blocking_rule)
                    if multi_res.blocking_rule is not None
                    else None
                )
                raise RateLimitTimeoutError(
                    f"Cannot acquire multi-limit tokens for key {safe_tag!r} within timeout "
                    f"(blocking_rule={multi_res.blocking_rule!r}, retry_after={wait_s:.3f}s)",
                    result=blocking,
                )
            base_sleep = wait_s if wait_s > 0.0 else min(_MIN_ACQUIRE_SLEEP, remaining_budget)
            max_jitter = min(jitter, max(0.0, remaining_budget - base_sleep))
            return base_sleep + (random.uniform(0.0, max_jitter) if max_jitter > 0.0 else 0.0)
        base_sleep = wait_s if wait_s > 0.0 else _MIN_ACQUIRE_SLEEP
        return base_sleep + (random.uniform(0.0, jitter) if jitter > 0.0 else 0.0)

    def _handle_sync_error(
        self,
        op_name: str,
        safe_tag: str,
        exc: Exception,
        fallback_fn: Callable[[], list[RateLimitResult]] | None,
    ) -> list[RateLimitResult]:
        logger.warning(
            "Multi rate limiter backend error (%s) for key=%r: %s", op_name, safe_tag, exc
        )
        if fallback_fn is not None:
            try:
                return fallback_fn()
            except _VALIDATION_ERRORS:
                raise
            except Exception as fb_exc:
                logger.warning(
                    "Multi rate limiter fallback error (%s) for key=%r: %s",
                    op_name,
                    safe_tag,
                    fb_exc,
                )
                if self.fail_open:
                    return self._fail_open_results()
                raise exc from fb_exc
        if self.fail_open:
            return self._fail_open_results()
        raise exc

    async def _handle_async_error(
        self,
        op_name: str,
        safe_tag: str,
        exc: Exception,
        fallback_fn: Callable[[], Awaitable[list[RateLimitResult]]] | None,
    ) -> list[RateLimitResult]:
        logger.warning(
            "Multi rate limiter backend error (%s) for key=%r: %s", op_name, safe_tag, exc
        )
        if fallback_fn is not None:
            try:
                return await fallback_fn()
            except _VALIDATION_ERRORS:
                raise
            except Exception as fb_exc:
                logger.warning(
                    "Multi rate limiter fallback error (%s) for key=%r: %s",
                    op_name,
                    safe_tag,
                    fb_exc,
                )
                if self.fail_open:
                    return self._fail_open_results()
                raise exc from fb_exc
        if self.fail_open:
            return self._fail_open_results()
        raise exc

    def _merge_reconcile_results(
        self,
        first: MultiLimitResult,
        second: MultiLimitResult,
        consume_names: set[str],
    ) -> MultiLimitResult:
        merged_map = dict(first.results)
        for name in consume_names:
            merged_map[name] = second.results[name]
        ordered = [merged_map[rule.name] for rule in self.rules]
        return self._aggregate_results(ordered)


class MultiRateLimiter(_BaseMultiLimiter):
    """Synchronous atomic multi-limit rate limiter (e.g., RPM + TPM)."""

    def __init__(
        self,
        backend: SyncMultiBackend,
        rules: Sequence[LimitRule],
        *,
        fail_open: bool = True,
        fallback: SyncMultiBackend | None = None,
        key_prefix: str = "tg:",
        max_key_length: int = 256,
        rejection_cache: bool = False,
        rejection_cache_max_keys: int = 10_000,
        rejection_cache_max_ttl: float = 5.0,
    ) -> None:
        if not isinstance(backend, SyncMultiBackend):
            raise TypeError("backend must implement SyncMultiBackend")
        if fallback is not None and not isinstance(fallback, SyncMultiBackend):
            raise TypeError("fallback must implement SyncMultiBackend")
        super().__init__(
            rules,
            fail_open=fail_open,
            key_prefix=key_prefix,
            max_key_length=max_key_length,
            rejection_cache=rejection_cache,
            rejection_cache_max_keys=rejection_cache_max_keys,
            rejection_cache_max_ttl=rejection_cache_max_ttl,
        )
        self.backend = backend
        self.fallback = fallback

    def allow(
        self, key: str, costs: Mapping[str, float] | None = None
    ) -> MultiLimitResult:
        """Atomically checks and deducts all configured rules (all-or-nothing)."""
        cost_list = self._resolve_allow_costs(costs)
        safe_tag, rule_keys = self._build_rule_keys(key)
        epoch: int | None = None
        t0 = 0.0
        if self._rejection_cache is not None:
            cached = self._check_rejection_cache(rule_keys, cost_list)
            if cached is not None:
                return cached
            epoch = self._rejection_cache.epoch()
            t0 = time.monotonic()

        items = [
            (rkey, cap, rate, cost)
            for (cap, rate), rkey, cost in zip(self._rule_caps_rates, rule_keys, cost_list)
        ]
        try:
            raw = self.backend.allow_many(items)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            fb = self.fallback
            raw = self._handle_sync_error(
                "allow_many",
                safe_tag,
                exc,
                (lambda: fb.allow_many(items)) if fb is not None else None,
            )
            return self._aggregate_results(raw)

        if self._rejection_cache is not None and any(not r.allowed for r in raw):
            self._record_rejections(
                rule_keys,
                cost_list,
                raw,
                expected_epoch=epoch,
                elapsed_rtt=time.monotonic() - t0,
            )
        return self._aggregate_results(raw)

    def consume(self, key: str, costs: Mapping[str, float]) -> MultiLimitResult:
        """Atomically force-deducts specified rule amounts (post-request LLM usage)."""
        cost_list = self._resolve_explicit_amounts(costs, param_name="costs")
        safe_tag, rule_keys = self._build_rule_keys(key)
        items = [
            (rkey, rule.capacity, rule.refill_rate, cost, rule.max_debt)
            for rule, rkey, cost in zip(self.rules, rule_keys, cost_list)
        ]
        try:
            raw = self.backend.consume_many(items)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            fb = self.fallback
            raw = self._handle_sync_error(
                "consume_many",
                safe_tag,
                exc,
                (lambda: fb.consume_many(items)) if fb is not None else None,
            )
        return self._aggregate_results(raw)

    def refund(self, key: str, amounts: Mapping[str, float]) -> MultiLimitResult:
        """Atomically refunds specified rule amounts back into existing buckets."""
        amt_list = self._resolve_explicit_amounts(amounts, param_name="amounts")
        safe_tag, rule_keys = self._build_rule_keys(key)
        items = [
            (rkey, rule.capacity, rule.refill_rate, amt)
            for rule, rkey, amt in zip(self.rules, rule_keys, amt_list)
        ]
        try:
            try:
                raw = self.backend.refund_many(items)
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:  # noqa: BLE001
                fb = self.fallback
                raw = self._handle_sync_error(
                    "refund_many",
                    safe_tag,
                    exc,
                    (lambda: fb.refund_many(items)) if fb is not None else None,
                )
            return self._aggregate_results(raw)
        finally:
            self._invalidate_rejections(rule_keys, amt_list)

    def reconcile(
        self,
        key: str,
        estimated: Mapping[str, float],
        actual: Mapping[str, float],
    ) -> MultiLimitResult:
        """Reconciles reserved rule amounts against actual usage.

        Note: when both refunds and consumes occur together, executes `refund()` then `consume()`
        as two separate backend operations.
        """
        refunds, consumes = self._validate_reconcile_maps(estimated, actual)
        if refunds and consumes:
            ref_res = self.refund(key, refunds)
            con_res = self.consume(key, consumes)
            return self._merge_reconcile_results(ref_res, con_res, set(consumes))
        if refunds:
            return self.refund(key, refunds)
        if consumes:
            return self.consume(key, consumes)
        return self.allow(key, {rule.name: 0.0 for rule in self.rules})

    def acquire(
        self,
        key: str,
        costs: Mapping[str, float] | None = None,
        *,
        timeout: float | None = None,
        jitter: float = 0.0,
    ) -> MultiLimitResult:
        """Blocks until all rules allow `costs` atomically or `timeout` elapses."""
        timeout_val, jitter_val = self._validate_acquire_params(timeout, jitter)
        deadline = (time.monotonic() + timeout_val) if timeout_val is not None else None
        while True:
            res = self.allow(key, costs)
            if res.allowed:
                return res
            sleep_for = self._compute_acquire_sleep(key, res, deadline, jitter_val)
            time.sleep(sleep_for)


class AsyncMultiRateLimiter(_BaseMultiLimiter):
    """Asynchronous atomic multi-limit rate limiter (e.g., RPM + TPM)."""

    def __init__(
        self,
        backend: AsyncMultiBackend,
        rules: Sequence[LimitRule],
        *,
        fail_open: bool = True,
        fallback: AsyncMultiBackend | None = None,
        key_prefix: str = "tg:",
        max_key_length: int = 256,
        rejection_cache: bool = False,
        rejection_cache_max_keys: int = 10_000,
        rejection_cache_max_ttl: float = 5.0,
    ) -> None:
        if not isinstance(backend, AsyncMultiBackend):
            raise TypeError("backend must implement AsyncMultiBackend")
        if fallback is not None and not isinstance(fallback, AsyncMultiBackend):
            raise TypeError("fallback must implement AsyncMultiBackend")
        super().__init__(
            rules,
            fail_open=fail_open,
            key_prefix=key_prefix,
            max_key_length=max_key_length,
            rejection_cache=rejection_cache,
            rejection_cache_max_keys=rejection_cache_max_keys,
            rejection_cache_max_ttl=rejection_cache_max_ttl,
        )
        self.backend = backend
        self.fallback = fallback

    async def allow(
        self, key: str, costs: Mapping[str, float] | None = None
    ) -> MultiLimitResult:
        """Asynchronously checks and deducts all configured rules atomically."""
        cost_list = self._resolve_allow_costs(costs)
        safe_tag, rule_keys = self._build_rule_keys(key)
        epoch: int | None = None
        t0 = 0.0
        if self._rejection_cache is not None:
            cached = self._check_rejection_cache(rule_keys, cost_list)
            if cached is not None:
                return cached
            epoch = self._rejection_cache.epoch()
            t0 = time.monotonic()

        items = [
            (rkey, cap, rate, cost)
            for (cap, rate), rkey, cost in zip(self._rule_caps_rates, rule_keys, cost_list)
        ]
        try:
            raw = await self.backend.allow_many(items)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            fb = self.fallback
            raw = await self._handle_async_error(
                "allow_many",
                safe_tag,
                exc,
                (lambda: fb.allow_many(items)) if fb is not None else None,
            )
            return self._aggregate_results(raw)

        if self._rejection_cache is not None and any(not r.allowed for r in raw):
            self._record_rejections(
                rule_keys,
                cost_list,
                raw,
                expected_epoch=epoch,
                elapsed_rtt=time.monotonic() - t0,
            )
        return self._aggregate_results(raw)

    async def consume(self, key: str, costs: Mapping[str, float]) -> MultiLimitResult:
        """Asynchronously force-deducts specified rule amounts."""
        cost_list = self._resolve_explicit_amounts(costs, param_name="costs")
        safe_tag, rule_keys = self._build_rule_keys(key)
        items = [
            (rkey, rule.capacity, rule.refill_rate, cost, rule.max_debt)
            for rule, rkey, cost in zip(self.rules, rule_keys, cost_list)
        ]
        try:
            raw = await self.backend.consume_many(items)
        except _VALIDATION_ERRORS:
            raise
        except Exception as exc:  # noqa: BLE001
            fb = self.fallback
            raw = await self._handle_async_error(
                "consume_many",
                safe_tag,
                exc,
                (lambda: fb.consume_many(items)) if fb is not None else None,
            )
        return self._aggregate_results(raw)

    async def refund(self, key: str, amounts: Mapping[str, float]) -> MultiLimitResult:
        """Asynchronously refunds specified rule amounts into existing buckets."""
        amt_list = self._resolve_explicit_amounts(amounts, param_name="amounts")
        safe_tag, rule_keys = self._build_rule_keys(key)
        items = [
            (rkey, rule.capacity, rule.refill_rate, amt)
            for rule, rkey, amt in zip(self.rules, rule_keys, amt_list)
        ]
        try:
            try:
                raw = await self.backend.refund_many(items)
            except _VALIDATION_ERRORS:
                raise
            except Exception as exc:  # noqa: BLE001
                fb = self.fallback
                raw = await self._handle_async_error(
                    "refund_many",
                    safe_tag,
                    exc,
                    (lambda: fb.refund_many(items)) if fb is not None else None,
                )
            return self._aggregate_results(raw)
        finally:
            self._invalidate_rejections(rule_keys, amt_list)

    async def reconcile(
        self,
        key: str,
        estimated: Mapping[str, float],
        actual: Mapping[str, float],
    ) -> MultiLimitResult:
        """Asynchronously reconciles reserved rule amounts against actual usage.

        Note: when both refunds and consumes occur together, executes `refund()` then `consume()`
        as two separate backend operations.
        """
        refunds, consumes = self._validate_reconcile_maps(estimated, actual)
        if refunds and consumes:
            ref_res = await self.refund(key, refunds)
            con_res = await self.consume(key, consumes)
            return self._merge_reconcile_results(ref_res, con_res, set(consumes))
        if refunds:
            return await self.refund(key, refunds)
        if consumes:
            return await self.consume(key, consumes)
        return await self.allow(key, {rule.name: 0.0 for rule in self.rules})

    async def acquire(
        self,
        key: str,
        costs: Mapping[str, float] | None = None,
        *,
        timeout: float | None = None,
        jitter: float = 0.0,
    ) -> MultiLimitResult:
        """Asynchronously waits until all rules allow `costs` atomically or `timeout` elapses."""
        timeout_val, jitter_val = self._validate_acquire_params(timeout, jitter)
        deadline = (time.monotonic() + timeout_val) if timeout_val is not None else None
        while True:
            res = await self.allow(key, costs)
            if res.allowed:
                return res
            sleep_for = self._compute_acquire_sleep(key, res, deadline, jitter_val)
            await asyncio.sleep(sleep_for)
