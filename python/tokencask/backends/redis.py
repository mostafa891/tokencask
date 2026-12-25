"""Distributed Redis / Valkey / Dragonfly rate limiting backends via atomic Lua."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from tokencask.core.models import RateLimitResult, validate_params

if TYPE_CHECKING:
    from redis import Redis as SyncRedisClient
    from redis.asyncio import Redis as AsyncRedisClient

_TOKEN_BUCKET_LUA = """
if redis.replicate_commands then
    redis.replicate_commands()
end

local key = KEYS[1]
local mode = ARGV[1]
local capacity = tonumber(ARGV[2])
local refill_rate = tonumber(ARGV[3])
local amount = tonumber(ARGV[4])
local max_debt = ARGV[5]

local t = redis.call('TIME')
local now = tonumber(t[1]) + (tonumber(t[2]) / 1000000.0)

local vals = redis.call('HMGET', key, 'tokens', 'last_refill')
local parsed_tokens = tonumber(vals[1])
local parsed_refill = tonumber(vals[2])
local exists = (parsed_tokens ~= nil) and (parsed_refill ~= nil)

local tokens = capacity
local last_refill = now
if exists then
    tokens = parsed_tokens
    last_refill = parsed_refill
end

local elapsed = math.max(0.0, now - last_refill)
local current = math.min(capacity, tokens + (elapsed * refill_rate))

local function fmt(val)
    if val == 0 then
        val = 0
    end
    return string.format("%.17g", val)
end

local function persist(remaining)
    if remaining == 0 then
        remaining = 0
    end
    local deficit = capacity - math.min(0.0, remaining)
    local ttl_ms = math.min(
        315360000000,
        math.max(1000, math.ceil((deficit / refill_rate) * 2000))
    )
    redis.call(
        'HSET',
        key,
        'tokens',
        string.format("%.17g", remaining),
        'last_refill',
        string.format("%.6f", now)
    )
    redis.call('PEXPIRE', key, ttl_ms)
end

if mode == 'allow' then
    if amount == 0 then
        local reset_after = math.max(0.0, (capacity - current) / refill_rate)
        return {1, fmt(current), "0", fmt(reset_after)}
    end
    if current >= amount then
        local remaining = current - amount
        persist(remaining)
        local reset_after = math.max(0.0, (capacity - remaining) / refill_rate)
        return {1, fmt(remaining), "0", fmt(reset_after)}
    else
        local retry_after = (amount - current) / refill_rate
        local reset_after = math.max(0.0, (capacity - current) / refill_rate)
        return {0, fmt(current), fmt(retry_after), fmt(reset_after)}
    end
elseif mode == 'consume' then
    if amount == 0 then
        local reset_after = math.max(0.0, (capacity - current) / refill_rate)
        return {1, fmt(current), "0", fmt(reset_after)}
    end
    local remaining = current - amount
    if remaining < -8.988465674311579e+307 then
        remaining = -8.988465674311579e+307
    end
    if max_debt ~= "" then
        local debt_limit = tonumber(max_debt)
        if remaining < -debt_limit then
            remaining = -debt_limit
        end
    end
    if remaining == 0 then
        remaining = 0
    end
    persist(remaining)
    local reset_after = math.max(0.0, (capacity - remaining) / refill_rate)
    return {1, fmt(remaining), "0", fmt(reset_after)}
elseif mode == 'refund' then
    if not exists then
        return {1, fmt(capacity), "0", "0"}
    end
    if amount == 0 then
        local reset_after = math.max(0.0, (capacity - current) / refill_rate)
        return {1, fmt(current), "0", fmt(reset_after)}
    end
    local remaining = math.min(capacity, current + amount)
    persist(remaining)
    local reset_after = math.max(0.0, (capacity - remaining) / refill_rate)
    return {1, fmt(remaining), "0", fmt(reset_after)}
end

return redis.error_reply("invalid tokencask mode")
"""

_MULTI_TOKEN_BUCKET_LUA = """
if redis.replicate_commands then
    redis.replicate_commands()
end

local mode = ARGV[1]
local n = #KEYS
if n == 0 then
    return {}
end

if mode ~= 'allow' and mode ~= 'consume' and mode ~= 'refund' then
    return redis.error_reply("invalid tokencask mode")
end

local t = redis.call('TIME')
local now = tonumber(t[1]) + (tonumber(t[2]) / 1000000.0)

local function fmt(val)
    if val == 0 then
        val = 0
    end
    return string.format("%.17g", val)
end

local function persist(key, remaining, capacity, refill_rate)
    if remaining == 0 then
        remaining = 0
    end
    local deficit = capacity - math.min(0.0, remaining)
    local ttl_ms = math.min(
        315360000000,
        math.max(1000, math.ceil((deficit / refill_rate) * 2000))
    )
    redis.call(
        'HSET',
        key,
        'tokens',
        string.format("%.17g", remaining),
        'last_refill',
        string.format("%.6f", now)
    )
    redis.call('PEXPIRE', key, ttl_ms)
end

local caps = {}
local rates = {}
local amounts = {}
local debts = {}
local exists_arr = {}
local currents = {}
local out = {}

local function emit(idx, ok_int, rem, retry, reset)
    local pos = (idx - 1) * 4
    out[pos + 1] = ok_int
    out[pos + 2] = rem
    out[pos + 3] = retry
    out[pos + 4] = reset
end

for i = 1, n do
    local base = 1 + (i - 1) * 4
    local cap = tonumber(ARGV[base + 1])
    local rate = tonumber(ARGV[base + 2])
    local amt = tonumber(ARGV[base + 3])
    caps[i] = cap
    rates[i] = rate
    amounts[i] = amt
    debts[i] = ARGV[base + 4]

    local vals = redis.call('HMGET', KEYS[i], 'tokens', 'last_refill')
    local parsed_tokens = tonumber(vals[1])
    local parsed_refill = tonumber(vals[2])
    local exists = (parsed_tokens ~= nil) and (parsed_refill ~= nil)
    exists_arr[i] = exists

    local tokens = cap
    local last_refill = now
    if exists then
        tokens = parsed_tokens
        last_refill = parsed_refill
    end
    local elapsed = math.max(0.0, now - last_refill)
    currents[i] = math.min(cap, tokens + (elapsed * rate))
end

if mode == 'allow' then
    local all_allowed = true
    for i = 1, n do
        if amounts[i] > 0 and currents[i] < amounts[i] then
            all_allowed = false
            break
        end
    end

    for i = 1, n do
        local cap = caps[i]
        local rate = rates[i]
        local amt = amounts[i]
        local cur = currents[i]
        if all_allowed then
            if amt == 0 then
                local reset_after = math.max(0.0, (cap - cur) / rate)
                emit(i, 1, fmt(cur), "0", fmt(reset_after))
            else
                local remaining = cur - amt
                if remaining == 0 then
                    remaining = 0
                end
                persist(KEYS[i], remaining, cap, rate)
                local reset_after = math.max(0.0, (cap - remaining) / rate)
                emit(i, 1, fmt(remaining), "0", fmt(reset_after))
            end
        else
            local item_ok = (amt == 0) or (cur >= amt)
            local retry_after = 0.0
            if not item_ok then
                retry_after = (amt - cur) / rate
            end
            local reset_after = math.max(0.0, (cap - cur) / rate)
            emit(i, item_ok and 1 or 0, fmt(cur), fmt(retry_after), fmt(reset_after))
        end
    end
    return out
elseif mode == 'consume' then
    for i = 1, n do
        local cap = caps[i]
        local rate = rates[i]
        local amt = amounts[i]
        local cur = currents[i]
        if amt == 0 then
            local reset_after = math.max(0.0, (cap - cur) / rate)
            emit(i, 1, fmt(cur), "0", fmt(reset_after))
        else
            local remaining = cur - amt
            if remaining < -8.988465674311579e+307 then
                remaining = -8.988465674311579e+307
            end
            if debts[i] ~= "" then
                local debt_limit = tonumber(debts[i])
                if remaining < -debt_limit then
                    remaining = -debt_limit
                end
            end
            if remaining == 0 then
                remaining = 0
            end
            persist(KEYS[i], remaining, cap, rate)
            local reset_after = math.max(0.0, (cap - remaining) / rate)
            emit(i, 1, fmt(remaining), "0", fmt(reset_after))
        end
    end
    return out
elseif mode == 'refund' then
    for i = 1, n do
        local cap = caps[i]
        local rate = rates[i]
        local amt = amounts[i]
        local cur = currents[i]
        if not exists_arr[i] then
            emit(i, 1, fmt(cap), "0", "0")
        elseif amt == 0 then
            local reset_after = math.max(0.0, (cap - cur) / rate)
            emit(i, 1, fmt(cur), "0", fmt(reset_after))
        else
            local remaining = math.min(cap, cur + amt)
            persist(KEYS[i], remaining, cap, rate)
            local reset_after = math.max(0.0, (cap - remaining) / rate)
            emit(i, 1, fmt(remaining), "0", fmt(reset_after))
        end
    end
    return out
end

return redis.error_reply("invalid tokencask mode")
"""


def _validate_key(key: str) -> None:
    if not isinstance(key, str):
        raise TypeError("key must be a str")
    if not key:
        raise ValueError("key must not be empty")


def _build_args(
    mode: str,
    capacity: float,
    refill_rate: float,
    amount: float,
    max_debt: float | None = None,
) -> list[str]:
    debt_arg = "" if max_debt is None else repr(float(max_debt))
    return [mode, repr(float(capacity)), repr(float(refill_rate)), repr(float(amount)), debt_arg]


def _validate_multi_key(key: str, seen: set[str]) -> None:
    _validate_key(key)
    if key in seen:
        raise ValueError("duplicate key in multi-limit operation")
    seen.add(key)


def _prepare_multi_allow(
    items: Sequence[tuple[str, float, float, float]],
) -> tuple[list[str], list[str], list[float]]:
    keys: list[str] = []
    args: list[str] = ["allow"]
    capacities: list[float] = []
    seen: set[str] = set()
    for key, capacity, refill_rate, cost in items:
        _validate_multi_key(key, seen)
        validate_params(capacity, refill_rate, cost, allow_exceed=False)
        cap_f = float(capacity)
        keys.append(key)
        capacities.append(cap_f)
        args.extend([repr(cap_f), repr(float(refill_rate)), repr(float(cost)), ""])
    return keys, args, capacities


def _prepare_multi_consume(
    items: Sequence[tuple[str, float, float, float, float | None]],
) -> tuple[list[str], list[str], list[float]]:
    keys: list[str] = []
    args: list[str] = ["consume"]
    capacities: list[float] = []
    seen: set[str] = set()
    for key, capacity, refill_rate, cost, max_debt in items:
        _validate_multi_key(key, seen)
        validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)
        cap_f = float(capacity)
        debt_arg = "" if max_debt is None else repr(float(max_debt))
        keys.append(key)
        capacities.append(cap_f)
        args.extend([repr(cap_f), repr(float(refill_rate)), repr(float(cost)), debt_arg])
    return keys, args, capacities


def _prepare_multi_refund(
    items: Sequence[tuple[str, float, float, float]],
) -> tuple[list[str], list[str], list[float]]:
    keys: list[str] = []
    args: list[str] = ["refund"]
    capacities: list[float] = []
    seen: set[str] = set()
    for key, capacity, refill_rate, amount in items:
        _validate_multi_key(key, seen)
        validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")
        cap_f = float(capacity)
        keys.append(key)
        capacities.append(cap_f)
        args.extend([repr(cap_f), repr(float(refill_rate)), repr(float(amount)), ""])
    return keys, args, capacities


def _parse_multi_results(
    raw: Sequence[Any], capacities: Sequence[float]
) -> list[RateLimitResult]:
    return [
        _parse_result(raw[idx * 4 : (idx + 1) * 4], cap)
        for idx, cap in enumerate(capacities)
    ]


def _parse_result(raw: Sequence[Any], capacity: float) -> RateLimitResult:
    allowed = bool(int(raw[0]))
    remaining = float(raw[1])
    if remaining == 0.0:
        remaining = 0.0
    retry_after = float(raw[2])
    reset_after = float(raw[3])
    return RateLimitResult(
        allowed=allowed,
        limit=float(capacity),
        remaining=remaining,
        retry_after=retry_after,
        reset_after=reset_after,
    )


class RedisBackend:
    """Synchronous Redis / Valkey / Dragonfly backend using a single atomic Lua script."""

    def __init__(self, client: SyncRedisClient) -> None:
        if not hasattr(client, "register_script"):
            raise TypeError("client must be a Redis-compatible client with register_script()")
        self._client = client
        self._script = client.register_script(_TOKEN_BUCKET_LUA)
        self._multi_script = client.register_script(_MULTI_TOKEN_BUCKET_LUA)

    def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=False)
        args = _build_args("allow", capacity, refill_rate, cost)
        raw: Sequence[Any] = self._script(keys=[key], args=args)
        return _parse_result(raw, capacity)

    def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)
        args = _build_args("consume", capacity, refill_rate, cost, max_debt=max_debt)
        raw: Sequence[Any] = self._script(keys=[key], args=args)
        return _parse_result(raw, capacity)

    def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")
        args = _build_args("refund", capacity, refill_rate, amount)
        raw: Sequence[Any] = self._script(keys=[key], args=args)
        return _parse_result(raw, capacity)

    def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        keys, args, capacities = _prepare_multi_allow(items)
        raw: Sequence[Any] = self._multi_script(keys=keys, args=args)
        return _parse_multi_results(raw, capacities)

    def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        keys, args, capacities = _prepare_multi_consume(items)
        raw: Sequence[Any] = self._multi_script(keys=keys, args=args)
        return _parse_multi_results(raw, capacities)

    def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        keys, args, capacities = _prepare_multi_refund(items)
        raw: Sequence[Any] = self._multi_script(keys=keys, args=args)
        return _parse_multi_results(raw, capacities)


class AsyncRedisBackend:
    """Asynchronous Redis / Valkey / Dragonfly backend using a single atomic Lua script."""

    def __init__(self, client: AsyncRedisClient) -> None:
        if not hasattr(client, "register_script"):
            raise TypeError("client must be an async Redis-compatible client with register_script()")
        self._client = client
        self._script = client.register_script(_TOKEN_BUCKET_LUA)
        self._multi_script = client.register_script(_MULTI_TOKEN_BUCKET_LUA)

    async def allow(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=False)
        args = _build_args("allow", capacity, refill_rate, cost)
        raw: Sequence[Any] = await self._script(keys=[key], args=args)
        return _parse_result(raw, capacity)

    async def consume(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        cost: float,
        *,
        max_debt: float | None = None,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, cost, allow_exceed=True, max_debt=max_debt)
        args = _build_args("consume", capacity, refill_rate, cost, max_debt=max_debt)
        raw: Sequence[Any] = await self._script(keys=[key], args=args)
        return _parse_result(raw, capacity)

    async def refund(
        self,
        key: str,
        capacity: float,
        refill_rate: float,
        amount: float,
    ) -> RateLimitResult:
        _validate_key(key)
        validate_params(capacity, refill_rate, amount, allow_exceed=True, cost_name="amount")
        args = _build_args("refund", capacity, refill_rate, amount)
        raw: Sequence[Any] = await self._script(keys=[key], args=args)
        return _parse_result(raw, capacity)

    async def allow_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        keys, args, capacities = _prepare_multi_allow(items)
        raw: Sequence[Any] = await self._multi_script(keys=keys, args=args)
        return _parse_multi_results(raw, capacities)

    async def consume_many(
        self,
        items: Sequence[tuple[str, float, float, float, float | None]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        keys, args, capacities = _prepare_multi_consume(items)
        raw: Sequence[Any] = await self._multi_script(keys=keys, args=args)
        return _parse_multi_results(raw, capacities)

    async def refund_many(
        self,
        items: Sequence[tuple[str, float, float, float]],
    ) -> list[RateLimitResult]:
        if not items:
            return []
        keys, args, capacities = _prepare_multi_refund(items)
        raw: Sequence[Any] = await self._multi_script(keys=keys, args=args)
        return _parse_multi_results(raw, capacities)
