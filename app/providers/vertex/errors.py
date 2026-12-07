"""google-genai / google-auth / httpx2 exception -> ProviderError mapping.

google-genai 3.7 raises ``errors.ClientError`` (4xx) / ``errors.ServerError`` (5xx), both
``errors.APIError`` with ``code`` (HTTP status), ``status`` (e.g. ``RESOURCE_EXHAUSTED``) and
``message``. Credentials (ADC) are loaded lazily on the first request, so google-auth errors
surface here too. The SDK's default HTTP backend is httpx2.
"""

from __future__ import annotations

import httpx2
from google.auth import exceptions as auth_errors
from google.genai import errors as genai_errors

from app.core.exceptions import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


def translate_vertex_error(exc: Exception) -> ProviderError | None:
    if isinstance(exc, genai_errors.APIError):
        return _from_api_error(exc)
    if isinstance(exc, auth_errors.DefaultCredentialsError | auth_errors.RefreshError):
        return ProviderAuthError(
            "Google credentials were not found or could not be refreshed "
            "(check Application Default Credentials: gcloud auth application-default login, "
            "GOOGLE_APPLICATION_CREDENTIALS or the attached service account)"
        )
    if isinstance(exc, auth_errors.TransportError):
        return ProviderUnavailableError("Could not reach the Google authentication service")
    if isinstance(exc, httpx2.TimeoutException):
        return ProviderTimeoutError("Provider request timed out")
    if isinstance(exc, httpx2.TransportError):
        return ProviderUnavailableError("Could not connect to provider")
    return None


def _from_api_error(exc: genai_errors.APIError) -> ProviderError:
    code = exc.code
    message = exc.message or "Vertex AI request failed"
    details = {"status": exc.status} if exc.status else None
    if code in (401, 403):
        # Do not echo the message: it can name the principal or project.
        return ProviderAuthError(
            "Provider rejected the credentials or permissions "
            "(check IAM roles, e.g. Vertex AI User, and that the Vertex AI API is enabled)",
            details=details,
        )
    if code == 429:
        # RESOURCE_EXHAUSTED: per-minute quota or shared capacity; transient on Vertex.
        return ProviderRateLimitError(message, details=details)
    if code in (408, 504):
        return ProviderTimeoutError(message, details=details)
    if code in (400, 422):
        return ProviderBadRequestError(message, details=details)
    if code >= 500 or code == 499:
        return ProviderUnavailableError(message, details=details)
    return ProviderError(message, details=details)  # 404 model not found, etc.
