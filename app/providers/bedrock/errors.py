"""botocore exception -> ProviderError mapping.

Error codes come from the bedrock-runtime service model (botocore 1.44). Errors raised inside a
ConverseStream arrive as ``EventStreamError`` whose code is the event member name, e.g.
``throttlingException`` (lower camel case), so codes are compared case-insensitively.
"""

from __future__ import annotations

from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    CredentialRetrievalError,
    EndpointConnectionError,
    HTTPClientError,
    NoCredentialsError,
    NoRegionError,
    ParamValidationError,
    PartialCredentialsError,
    ReadTimeoutError,
    SSOError,
    TokenRetrievalError,
)

from app.core.exceptions import (
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

_CREDENTIAL_ERRORS = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    TokenRetrievalError,
    SSOError,
)


def translate_bedrock_error(exc: Exception) -> ProviderError | None:
    if isinstance(exc, ClientError):
        return _from_client_error(exc)
    if isinstance(exc, ReadTimeoutError | ConnectTimeoutError):
        return ProviderTimeoutError("Provider request timed out")
    if isinstance(exc, EndpointConnectionError | HTTPClientError):
        return ProviderUnavailableError("Could not connect to provider")
    if isinstance(exc, _CREDENTIAL_ERRORS):
        return ProviderAuthError(
            "AWS credentials were not found or could not be loaded "
            "(check the AWS default credential chain: profile, SSO, role)"
        )
    if isinstance(exc, NoRegionError):
        return ProviderError("AWS region is not configured")
    if isinstance(exc, ParamValidationError):
        # Our request did not match the service model: an adapter bug, not a caller error.
        return ProviderError("Request rejected by the Bedrock SDK parameter validation")
    return None


def _from_client_error(exc: ClientError) -> ProviderError:
    error = exc.response.get("Error", {})
    code = str(error.get("Code", "")).lower()
    message = str(error.get("Message") or "Bedrock request failed")
    details = {"code": error.get("Code")}
    match code:
        case "accessdeniedexception" | "unrecognizedclientexception" | "expiredtokenexception":
            # Do not echo the message: it can include the IAM principal ARN.
            return ProviderAuthError(
                "Provider rejected the credentials or permissions "
                "(check IAM permissions and Bedrock model access in this region)",
                details=details,
            )
        case "throttlingexception":
            return ProviderRateLimitError(message, details=details)
        case "servicequotaexceededexception":
            return ProviderQuotaExceededError(message, details=details)
        case "modeltimeoutexception":
            return ProviderTimeoutError(message, details=details)
        case "serviceunavailableexception" | "internalserverexception" | "modelnotreadyexception":
            return ProviderUnavailableError(message, details=details)
        case "validationexception":
            return ProviderBadRequestError(message, details=details)
        case "resourcenotfoundexception":
            return ProviderError(message, details=details)
        case _:
            # ModelErrorException, ModelStreamErrorException and anything new.
            return ProviderError(message, details=details)
