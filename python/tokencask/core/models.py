"""Core data models, exceptions, parameter validation, and key normalization."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    """Immutable result of a rate limit check or token mutation."""

    __slots__ = ("allowed", "limit", "remaining", "reset_after", "retry_after")

    allowed: bool
    limit: float
    remaining: float
    retry_after: float
    reset_after: float


class RateLimitError(Exception):
    """Base exception for TokenCask errors."""


class CostExceedsCapacityError(RateLimitError, ValueError):
    """Raised when a single request cost exceeds the bucket capacity."""


class RateLimitTimeoutError(RateLimitError, TimeoutError):
    """Raised when `acquire()` cannot obtain tokens within the requested timeout."""

    def __init__(
        self,
        message: str = "Timed out waiting for rate limit tokens",
        *,
        result: RateLimitResult | None = None,
    ) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class LimitRule:
    """Configuration for one named bucket inside a multi-limit check (e.g., RPM or TPM)."""

    name: str
    capacity: float
    refill_rate: float
    default_cost: float = 1.0
    max_debt: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("name must be a str")
        if not self.name:
            raise ValueError("name must not be empty")
        validate_params(
            self.capacity,
            self.refill_rate,
            self.default_cost,
            allow_exceed=False,
            max_debt=self.max_debt,
            cost_name="default_cost",
        )
        object.__setattr__(self, "capacity", float(self.capacity))
        object.__setattr__(self, "refill_rate", float(self.refill_rate))
        object.__setattr__(self, "default_cost", float(self.default_cost))
        if self.max_debt is not None:
            object.__setattr__(self, "max_debt", float(self.max_debt))


@dataclass(frozen=True)
class MultiLimitResult:
    """Aggregated outcome of an atomic multi-limit operation."""

    allowed: bool
    results: dict[str, RateLimitResult]
    retry_after: float
    reset_after: float
    blocking_rule: str | None = None


def ensure_finite_number(value: float, name: str) -> float:
    """Validates that `value` is a finite numeric value (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number")
    return numeric


def validate_params(
    capacity: float,
    refill_rate: float,
    cost: float,
    *,
    allow_exceed: bool = False,
    max_debt: float | None = None,
    cost_name: str = "cost",
) -> None:
    """Validates rate limiter inputs consistently across all backends."""
    cap = ensure_finite_number(capacity, "capacity")
    if cap <= 0.0:
        raise ValueError("capacity must be > 0")

    rate = ensure_finite_number(refill_rate, "refill_rate")
    if rate <= 0.0:
        raise ValueError("refill_rate must be > 0")

    amt = ensure_finite_number(cost, cost_name)
    if amt < 0.0:
        raise ValueError(f"{cost_name} must be >= 0")

    if max_debt is not None:
        debt = ensure_finite_number(max_debt, "max_debt")
        if debt < 0.0:
            raise ValueError("max_debt must be >= 0")

    if not allow_exceed and amt > cap:
        raise CostExceedsCapacityError(
            f"{cost_name} ({amt}) exceeds bucket capacity ({cap})"
        )


def validate_key_config(prefix: str, max_length: int, *, length_name: str = "max_length") -> None:
    """Validates key prefix and maximum byte budget (`prefix` + `sha256:` + 64 hex chars)."""
    if not isinstance(prefix, str):
        raise TypeError("key_prefix must be a str")
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise TypeError(f"{length_name} must be an int")
    min_length = len(prefix.encode("utf-8")) + 71
    if max_length < min_length:
        raise ValueError(f"{length_name} must be >= {min_length} to accommodate hashed keys")


def normalize_key(prefix: str, key: str, max_length: int = 256) -> str:
    """Builds a prefixed key and hashes oversized keys to prevent memory/Redis DoS."""
    validate_key_config(prefix, max_length, length_name="max_length")
    if not isinstance(key, str):
        raise TypeError("key must be a str")
    if not key:
        raise ValueError("key must not be empty")

    full_key = f"{prefix}{key}"
    if len(full_key.encode("utf-8")) <= max_length:
        return full_key

    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"{prefix}sha256:{digest}"
