"""Application error hierarchy.

Every error the API returns uses one envelope (see app/api/errors.py):

    {"error": {"code": "...", "message": "...", "request_id": "...", "provider": "...?",
               "details": {...}?}}

Provider adapters translate SDK-specific exceptions into the ``Provider*Error`` classes below,
so services and the API layer never see SDK exception types.
"""

from __future__ import annotations

from typing import Any, ClassVar


class AppError(Exception):
    status_code: ClassVar[int] = 500
    code: ClassVar[str] = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        provider: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        self.provider = provider


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class InvalidRequestError(AppError):
    status_code = 400
    code = "invalid_request"


class CapabilityNotSupportedError(AppError):
    """The selected provider/model cannot do what was asked. Never silently degraded."""

    status_code = 422
    code = "capability_not_supported"


class ContentRefusedError(AppError):
    """The model or the provider's safety layer declined to produce the requested content."""

    status_code = 422
    code = "content_refused"


class ConfigurationError(AppError):
    status_code = 500
    code = "configuration_error"


class FeatureNotConfiguredError(AppError):
    """An optional feature was called but its backing service is not configured
    (e.g. conversations without DATABASE_URL)."""

    status_code = 503
    code = "feature_not_configured"


class DatabaseUnavailableError(AppError):
    status_code = 503
    code = "database_unavailable"


class VectorStoreUnavailableError(AppError):
    status_code = 503
    code = "vector_store_unavailable"


class PayloadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaTypeError(AppError):
    status_code = 415
    code = "unsupported_media_type"


class DocumentUnreadableError(AppError):
    """An uploaded document could not be read (corrupt, encrypted, or without text)."""

    status_code = 422
    code = "document_unreadable"


# --- Provider errors (raised only by provider adapters) -------------------------------------


class ProviderError(AppError):
    status_code = 502
    code = "provider_error"
    retryable: ClassVar[bool] = False


class ModelOutputError(ProviderError):
    """The model answered, but not in the required form (e.g. invalid structured output)."""

    code = "invalid_model_output"


class ToolLoopLimitError(ModelOutputError):
    """The model kept calling tools past the configured iteration limit."""

    code = "tool_iteration_limit"


class ProviderAuthError(ProviderError):
    """Credentials missing, invalid or lacking permission. 502: it is our upstream that failed,
    not the caller's authentication."""

    code = "provider_auth_error"


class ProviderBadRequestError(ProviderError):
    status_code = 400
    code = "provider_bad_request"


class ProviderRateLimitError(ProviderError):
    status_code = 429
    code = "provider_rate_limited"
    retryable = True

    def __init__(self, message: str, *, retry_after: float | None = None, **kw: Any) -> None:
        super().__init__(message, **kw)
        self.retry_after = retry_after


class ProviderQuotaExceededError(ProviderError):
    """Account quota/billing limit reached. Not retryable, unlike a transient rate limit."""

    status_code = 429
    code = "provider_quota_exceeded"


class ProviderTimeoutError(ProviderError):
    status_code = 504
    code = "provider_timeout"
    retryable = True


class ProviderUnavailableError(ProviderError):
    status_code = 503
    code = "provider_unavailable"
    retryable = True
