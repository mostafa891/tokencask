"""Core TokenCask abstractions, models, and rate limiter interfaces."""

from tokencask.core.limiter import AsyncRateLimiter, RateLimiter
from tokencask.core.models import (
    CostExceedsCapacityError,
    LimitRule,
    MultiLimitResult,
    RateLimitError,
    RateLimitResult,
    RateLimitTimeoutError,
    normalize_key,
    validate_params,
)
from tokencask.core.multi import AsyncMultiRateLimiter, MultiRateLimiter
from tokencask.core.protocol import (
    AsyncBackend,
    AsyncMultiBackend,
    SyncBackend,
    SyncMultiBackend,
)

__all__ = [
    "AsyncBackend",
    "AsyncMultiBackend",
    "AsyncMultiRateLimiter",
    "AsyncRateLimiter",
    "CostExceedsCapacityError",
    "LimitRule",
    "MultiLimitResult",
    "MultiRateLimiter",
    "RateLimitError",
    "RateLimitResult",
    "RateLimitTimeoutError",
    "RateLimiter",
    "SyncBackend",
    "SyncMultiBackend",
    "normalize_key",
    "validate_params",
]
