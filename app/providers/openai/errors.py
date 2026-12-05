"""OpenAI SDK exception -> ProviderError mapping (also used for Azure OpenAI)."""

from __future__ import annotations

import openai
import pydantic

from app.core.exceptions import (
    ModelOutputError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


def translate_openai_error(exc: Exception) -> ProviderError | None:
    # Order matters: APITimeoutError is a subclass of APIConnectionError.
    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError("Provider request timed out")
    if isinstance(exc, openai.APIConnectionError):
        return ProviderUnavailableError("Could not connect to provider")
    if isinstance(exc, openai.AuthenticationError | openai.PermissionDeniedError):
        # Do not echo the provider message: it can describe the credential.
        return ProviderAuthError("Provider rejected the credentials or permissions")
    if isinstance(exc, openai.RateLimitError):
        if _error_code(exc) == "insufficient_quota":
            return ProviderQuotaExceededError("Provider quota exhausted")
        return ProviderRateLimitError("Provider rate limit reached", retry_after=_retry_after(exc))
    if isinstance(exc, openai.NotFoundError):
        return ProviderError("Model or resource not found at provider")
    if isinstance(exc, openai.BadRequestError | openai.UnprocessableEntityError):
        return ProviderBadRequestError(
            exc.message, details={"code": _error_code(exc)} if _error_code(exc) else None
        )
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return ProviderUnavailableError(f"Provider error (HTTP {exc.status_code})")
        return ProviderError(f"Unexpected provider response (HTTP {exc.status_code})")
    if isinstance(exc, pydantic.ValidationError):
        return ModelOutputError("Model output did not match the requested schema")
    return None


def _error_code(exc: openai.APIStatusError) -> str | None:
    body = exc.body
    if isinstance(body, dict):
        code = body.get("code") or (body.get("error") or {}).get("code")
        return str(code) if code else None
    return None


def _retry_after(exc: openai.APIStatusError) -> float | None:
    headers = exc.response.headers
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value:
            try:
                return float(value) * scale
            except ValueError:
                continue  # HTTP-date form: fall back to exponential backoff
    return None
