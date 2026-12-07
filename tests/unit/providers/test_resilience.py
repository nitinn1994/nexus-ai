from __future__ import annotations

import asyncio

import pytest

from app.core.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.resilience import RetryPolicy, call_provider

FAST = RetryPolicy(max_attempts=3, initial_backoff=0, max_backoff=0, timeout_seconds=1)


class SdkBoom(Exception):
    pass


def translate(exc: Exception) -> ProviderError | None:
    return ProviderUnavailableError("down") if isinstance(exc, SdkBoom) else None


async def run(fn: object, policy: RetryPolicy = FAST) -> object:
    return await call_provider(
        fn,  # type: ignore[arg-type]
        policy=policy,
        translate=translate,
        provider="p",
        operation="op",
    )


async def test_retries_translated_retryable_errors() -> None:
    calls = 0

    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise SdkBoom
        return "ok"

    assert await run(flaky) == "ok"
    assert calls == 3


async def test_non_retryable_error_raised_once() -> None:
    calls = 0

    async def denied() -> None:
        nonlocal calls
        calls += 1
        raise ProviderAuthError("no")

    with pytest.raises(ProviderAuthError):
        await run(denied)
    assert calls == 1


async def test_unknown_exceptions_propagate_untranslated() -> None:
    async def bug() -> None:
        raise KeyError("x")

    with pytest.raises(KeyError):
        await run(bug)


async def test_timeout_becomes_provider_timeout_and_is_retried() -> None:
    calls = 0

    async def slow() -> None:
        nonlocal calls
        calls += 1
        await asyncio.sleep(1)

    policy = RetryPolicy(max_attempts=2, initial_backoff=0, max_backoff=0, timeout_seconds=0.01)
    with pytest.raises(ProviderTimeoutError) as exc:
        await run(slow, policy)
    assert calls == 2
    assert exc.value.provider == "p"


async def test_translated_error_gets_provider_name() -> None:
    async def boom() -> None:
        raise SdkBoom

    with pytest.raises(ProviderUnavailableError) as exc:
        await run(boom, RetryPolicy(max_attempts=1, timeout_seconds=1))
    assert exc.value.provider == "p"
    assert isinstance(exc.value.__cause__, SdkBoom)


def test_backoff_grows_with_jitter_and_respects_bounds() -> None:
    from unittest.mock import Mock

    from tenacity import RetryCallState

    from app.core.exceptions import ProviderRateLimitError, ProviderUnavailableError
    from app.providers.resilience import _make_wait

    policy = RetryPolicy(max_attempts=10, initial_backoff=0.5, max_backoff=8.0)
    wait = _make_wait(policy)

    def state(attempt: int, exc: Exception) -> RetryCallState:
        s = Mock(spec=RetryCallState)
        s.attempt_number = attempt
        s.outcome = Mock()
        s.outcome.exception.return_value = exc
        return s

    unavailable = ProviderUnavailableError("down")
    for attempt, base in [(1, 0.5), (2, 1.0), (3, 2.0)]:
        delay = wait(state(attempt, unavailable))
        assert base <= delay <= base + 0.5
    assert wait(state(9, unavailable)) == 8.0  # capped
    assert wait(state(1, ProviderRateLimitError("slow", retry_after=3))) == 3
    assert wait(state(1, ProviderRateLimitError("slow", retry_after=60))) == 8.0
