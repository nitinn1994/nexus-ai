"""Timeouts, retries and SDK-error translation shared by all provider adapters.

SDK built-in retries are disabled in each adapter, so this is the single retry layer.
Only errors marked ``retryable`` (rate limits, timeouts, 5xx/unavailable) are retried.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
    wait_random,
)

from app.core.exceptions import (
    AppError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
from app.core.logging import get_logger

log = get_logger(__name__)

# Returns the AppError to raise instead (usually a ProviderError), or None to re-raise as is.
ErrorTranslator = Callable[[Exception], AppError | None]


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_backoff: float = 0.5
    max_backoff: float = 8.0
    timeout_seconds: float = 60.0


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, ProviderError) and exc.retryable


def _make_wait(policy: RetryPolicy) -> Callable[[RetryCallState], float]:
    # Exponential backoff plus random jitter. Built from primitives that are stable across
    # tenacity 9.x (google-genai 3.7 caps tenacity below 9.2, where wait_exponential_jitter's
    # arguments changed).
    exponential = wait_exponential(multiplier=policy.initial_backoff, max=policy.max_backoff)
    jitter = wait_random(0, policy.initial_backoff)

    def backoff(state: RetryCallState) -> float:
        return min(exponential(state) + jitter(state), policy.max_backoff)

    def wait(state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, ProviderRateLimitError) and exc.retry_after is not None:
            return min(exc.retry_after, policy.max_backoff)
        return backoff(state)

    return wait


async def translate_errors[T](
    fn: Callable[[], Awaitable[T]], translate: ErrorTranslator, *, provider: str
) -> T:
    """Run ``fn``; convert SDK exceptions into AppErrors (normally ProviderError subclasses)."""
    try:
        return await fn()
    except ProviderError as exc:
        # Raised by adapter mapping code (not the SDK): make sure it names the provider.
        exc.provider = exc.provider or provider
        raise
    except AppError:
        raise
    except Exception as exc:
        translated = translate(exc)
        if translated is None:
            raise
        translated.provider = translated.provider or provider
        raise translated from exc


async def call_provider[T](
    fn: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    translate: ErrorTranslator,
    provider: str,
    operation: str,
) -> T:
    """Timeout per attempt + translated errors + retry on retryable errors."""

    async def attempt() -> T:
        # asyncio.timeout raises TimeoutError on exit of the block, so convert it out here.
        try:
            async with asyncio.timeout(policy.timeout_seconds):
                return await translate_errors(fn, translate, provider=provider)
        except TimeoutError as exc:
            raise ProviderTimeoutError(
                f"Provider did not respond within {policy.timeout_seconds}s", provider=provider
            ) from exc

    def before_sleep(state: RetryCallState) -> None:
        exc = state.outcome.exception() if state.outcome else None
        log.warning(
            "provider_retry",
            provider=provider,
            operation=operation,
            attempt=state.attempt_number,
            error=type(exc).__name__,
        )

    retrying = AsyncRetrying(
        stop=stop_after_attempt(policy.max_attempts),
        wait=_make_wait(policy),
        retry=retry_if_exception(_is_retryable),
        before_sleep=before_sleep,
        reraise=True,
    )
    async for attempt_ctx in retrying:
        with attempt_ctx:
            return await attempt()
    raise AssertionError("unreachable")  # pragma: no cover
