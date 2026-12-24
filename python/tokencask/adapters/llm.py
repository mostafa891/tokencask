"""Zero-SDK-dependency LLM token budget & streaming reconciliation helpers."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Callable, Generator, Iterator, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Any

from tokencask.core.limiter import AsyncRateLimiter, RateLimiter
from tokencask.core.models import RateLimitError, RateLimitResult, ensure_finite_number

if TYPE_CHECKING:
    from typing_extensions import Self


class RateLimitExceededError(RateLimitError):
    """Raised by `token_budget` / `track_stream` when the initial reservation is denied."""

    def __init__(self, result: RateLimitResult, message: str = "Rate limit exceeded") -> None:
        super().__init__(message)
        self.result = result


def _read_field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _find_usage(chunk: Any) -> Any:
    usage = _read_field(chunk, "usage")
    if usage is None:
        msg = _read_field(chunk, "message")
        if msg is not None:
            usage = _read_field(msg, "usage")
    if usage is None:
        # Google Gemini SDK (`usage_metadata`)
        usage = _read_field(chunk, "usage_metadata")
    return usage


def _validate_non_negative(value: float, name: str) -> float:
    num = ensure_finite_number(value, name)
    if num < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return num


def _first_present(obj: Any, *keys: str) -> Any:
    for key in keys:
        val = _read_field(obj, key)
        if val is not None:
            return val
    return None


class _UsageAccumulator:
    """Tracks cumulative usage across split events (OpenAI, Anthropic, and Google Gemini)."""

    def __init__(self, *, input_weight: float = 1.0, output_weight: float = 1.0) -> None:
        self._input_weight = _validate_non_negative(input_weight, "input_weight")
        self._output_weight = _validate_non_negative(output_weight, "output_weight")
        self._input_tokens: float | None = None
        self._output_tokens: float | None = None

    def extract(self, chunk: Any) -> float | None:
        usage = _find_usage(chunk)
        if usage is None:
            return None

        prompt = _first_present(usage, "prompt_tokens", "input_tokens", "prompt_token_count")
        if prompt is not None:
            self._input_tokens = float(prompt)

        completion = _first_present(
            usage, "completion_tokens", "output_tokens", "candidates_token_count"
        )
        if completion is not None:
            self._output_tokens = float(completion)

        total = _first_present(usage, "total_tokens", "total_token_count")
        has_custom_weights = self._input_weight != 1.0 or self._output_weight != 1.0

        if has_custom_weights and (self._input_tokens is not None or self._output_tokens is not None):
            return (self._input_tokens or 0.0) * self._input_weight + (
                self._output_tokens or 0.0
            ) * self._output_weight

        if total is not None:
            return float(total) * self._input_weight if has_custom_weights else float(total)

        if self._input_tokens is None and self._output_tokens is None:
            return None
        return (self._input_tokens or 0.0) + (self._output_tokens or 0.0)


def default_usage_extractor(
    chunk: Any,
    *,
    input_weight: float = 1.0,
    output_weight: float = 1.0,
) -> float | None:
    """Stateless single-chunk extractor for OpenAI, Anthropic, Gemini, or dict payloads."""
    return _UsageAccumulator(input_weight=input_weight, output_weight=output_weight).extract(chunk)


class TokenBudget:
    """Synchronous reserve-then-reconcile context manager for LLM calls."""

    def __init__(
        self,
        limiter: RateLimiter,
        key: str,
        *,
        estimated: float,
        refund_on_error: bool = True,
    ) -> None:
        self._limiter = limiter
        self._key = key
        self.estimated = _validate_non_negative(estimated, "estimated")
        self._refund_on_error = refund_on_error
        self.actual: float | None = None
        self.reservation: RateLimitResult | None = None
        self.reconciliation: RateLimitResult | None = None

    def record_actual(self, actual_tokens: float) -> None:
        """Records actual token usage reported by the LLM provider."""
        self.actual = _validate_non_negative(actual_tokens, "actual_tokens")

    def __enter__(self) -> Self:
        res = self._limiter.allow(self._key, cost=self.estimated)
        if not res.allowed:
            raise RateLimitExceededError(res)
        self.reservation = res
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.actual is not None:
            self.reconciliation = self._limiter.reconcile(self._key, self.estimated, self.actual)
        elif (
            exc_type is not None
            and issubclass(exc_type, Exception)
            and self._refund_on_error
            and self.estimated > 0.0
        ):
            self.reconciliation = self._limiter.refund(self._key, self.estimated)


class AsyncTokenBudget:
    """Asynchronous reserve-then-reconcile context manager for LLM calls."""

    def __init__(
        self,
        limiter: AsyncRateLimiter,
        key: str,
        *,
        estimated: float,
        refund_on_error: bool = True,
    ) -> None:
        self._limiter = limiter
        self._key = key
        self.estimated = _validate_non_negative(estimated, "estimated")
        self._refund_on_error = refund_on_error
        self.actual: float | None = None
        self.reservation: RateLimitResult | None = None
        self.reconciliation: RateLimitResult | None = None

    def record_actual(self, actual_tokens: float) -> None:
        """Records actual token usage reported by the LLM provider."""
        self.actual = _validate_non_negative(actual_tokens, "actual_tokens")

    async def __aenter__(self) -> Self:
        res = await self._limiter.allow(self._key, cost=self.estimated)
        if not res.allowed:
            raise RateLimitExceededError(res)
        self.reservation = res
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.actual is not None:
            self.reconciliation = await self._limiter.reconcile(
                self._key, self.estimated, self.actual
            )
        elif (
            exc_type is not None
            and issubclass(exc_type, Exception)
            and self._refund_on_error
            and self.estimated > 0.0
        ):
            self.reconciliation = await self._limiter.refund(self._key, self.estimated)


def token_budget(
    limiter: RateLimiter,
    key: str,
    *,
    estimated: float,
    refund_on_error: bool = True,
) -> TokenBudget:
    """Creates a synchronous `TokenBudget` reserve-then-reconcile context manager."""
    return TokenBudget(limiter, key, estimated=estimated, refund_on_error=refund_on_error)


def async_token_budget(
    limiter: AsyncRateLimiter,
    key: str,
    *,
    estimated: float,
    refund_on_error: bool = True,
) -> AsyncTokenBudget:
    """Creates an asynchronous `AsyncTokenBudget` reserve-then-reconcile context manager."""
    return AsyncTokenBudget(limiter, key, estimated=estimated, refund_on_error=refund_on_error)


def track_stream(
    limiter: RateLimiter,
    key: str,
    stream: Iterator[Any],
    *,
    estimated: float,
    usage_extractor: Callable[[Any], float | None] | None = None,
    input_weight: float = 1.0,
    output_weight: float = 1.0,
    refund_on_error: bool = True,
) -> Generator[Any, None, None]:
    """Wraps a sync LLM chunk stream, reserving `estimated` and reconciling on completion."""
    extractor = (
        usage_extractor
        or _UsageAccumulator(input_weight=input_weight, output_weight=output_weight).extract
    )
    with TokenBudget(limiter, key, estimated=estimated, refund_on_error=refund_on_error) as budget:
        for chunk in stream:
            tokens = extractor(chunk)
            if tokens is not None:
                budget.record_actual(tokens)
            yield chunk


async def async_track_stream(
    limiter: AsyncRateLimiter,
    key: str,
    stream: AsyncIterator[Any],
    *,
    estimated: float,
    usage_extractor: Callable[[Any], float | None] | None = None,
    input_weight: float = 1.0,
    output_weight: float = 1.0,
    refund_on_error: bool = True,
) -> AsyncGenerator[Any, None]:
    """Wraps an async LLM chunk stream, reserving `estimated` and reconciling on completion."""
    extractor = (
        usage_extractor
        or _UsageAccumulator(input_weight=input_weight, output_weight=output_weight).extract
    )
    async with AsyncTokenBudget(
        limiter, key, estimated=estimated, refund_on_error=refund_on_error
    ) as budget:
        async for chunk in stream:
            tokens = extractor(chunk)
            if tokens is not None:
                budget.record_actual(tokens)
            yield chunk
