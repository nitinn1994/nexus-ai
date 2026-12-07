"""Azure OpenAI adapter (ADR-0005).

Uses the standard ``openai.AsyncOpenAI`` client against the Azure OpenAI **v1** endpoint
(``https://<resource>.openai.azure.com/openai/v1/``, no ``api-version``), as documented by
Microsoft. Requests and responses are the OpenAI Responses / Embeddings API, so the OpenAI
adapter's mapping is reused unchanged; ``model`` is the Azure *deployment* name.

Authentication:
- default: Microsoft Entra ID. ``azure.identity.aio.DefaultAzureCredential`` wrapped by
  ``get_bearer_token_provider(credential, scope)`` is passed as ``api_key``; openai 3.x calls
  the async provider before each request, so tokens refresh automatically.
- ``AZURE_OPENAI_API_KEY`` set: the key is used instead (development fallback).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import openai
from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncOpenAI

from app.core.config import ProviderName, Settings
from app.core.exceptions import AppError, ContentRefusedError
from app.providers.capabilities import CapabilityResolver
from app.providers.openai.errors import translate_openai_error
from app.providers.openai.provider import (
    BASELINE_CAPABILITIES as OPENAI_BASELINE,
)
from app.providers.openai.provider import (
    OpenAIChatProvider,
    OpenAIEmbeddingProvider,
)
from app.providers.resilience import RetryPolicy

# Same API surface as OpenAI. Narrow per deployment with MODEL_CAPABILITY_OVERRIDES
# (patterns match deployment names).
BASELINE_CAPABILITIES = OPENAI_BASELINE

TokenProvider = Callable[[], Awaitable[str]]


def translate_azure_error(exc: Exception) -> AppError | None:
    """OpenAI error mapping plus Azure's content filter.

    Azure rejects input blocked by its guardrails with HTTP 400 and code ``content_filter``;
    that is a refusal (422 ``content_refused``), not a malformed request.
    """
    if isinstance(exc, openai.BadRequestError) and _code(exc) == "content_filter":
        return ContentRefusedError("The request was blocked by the Azure content filter")
    return translate_openai_error(exc)


def _code(exc: openai.APIStatusError) -> str | None:
    code = getattr(exc, "code", None)
    if code:
        return str(code)
    body = exc.body
    if isinstance(body, dict):
        inner = body.get("code") or (body.get("error") or {}).get("code")
        return str(inner) if inner else None
    return None


class _OwnsCredential:
    """Mixin: close the Entra credential (if any) after the HTTP client."""

    _credential: DefaultAzureCredential | None

    async def _close_credential(self) -> None:
        if self._credential is not None:
            await self._credential.close()


class AzureOpenAIChatProvider(OpenAIChatProvider, _OwnsCredential):
    name = ProviderName.AZURE

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        default_model: str,
        capabilities: CapabilityResolver,
        retry: RetryPolicy,
        credential: DefaultAzureCredential | None = None,
    ) -> None:
        super().__init__(
            client, default_model=default_model, capabilities=capabilities, retry=retry
        )
        self._credential = credential

    def _translate_error(self, exc: Exception) -> AppError | None:
        return translate_azure_error(exc)

    async def aclose(self) -> None:
        await super().aclose()
        await self._close_credential()


class AzureOpenAIEmbeddingProvider(OpenAIEmbeddingProvider, _OwnsCredential):
    name = ProviderName.AZURE

    def __init__(
        self,
        client: AsyncOpenAI,
        *,
        model: str,
        retry: RetryPolicy,
        dimensions: int | None = None,
        credential: DefaultAzureCredential | None = None,
    ) -> None:
        super().__init__(client, model=model, retry=retry, dimensions=dimensions)
        self._credential = credential

    def _translate_error(self, exc: Exception) -> AppError | None:
        return translate_azure_error(exc)

    async def aclose(self) -> None:
        await super().aclose()
        await self._close_credential()


# --- factories (used by the registry) -------------------------------------------------------


def v1_base_url(endpoint: str) -> str:
    """``https://<resource>.openai.azure.com`` -> ``.../openai/v1/`` (idempotent)."""
    base = endpoint.rstrip("/")
    if not base.endswith("/openai/v1"):
        base += "/openai/v1"
    return base + "/"


def build_client(
    settings: Settings, **overrides: Any
) -> tuple[AsyncOpenAI, DefaultAzureCredential | None]:
    """Return the client and the Entra credential it owns (None when an API key is used)."""
    s = settings.azure
    assert s.openai_endpoint is not None  # guaranteed by settings validation
    credential: DefaultAzureCredential | None = None
    api_key: str | TokenProvider
    if s.openai_api_key is not None:
        api_key = s.openai_api_key.get_secret_value()
    else:
        # Constructing the credential does not fetch a token; the first request does.
        credential = DefaultAzureCredential()
        api_key = get_bearer_token_provider(credential, s.openai_token_scope)
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=v1_base_url(s.openai_endpoint),
        timeout=settings.request_timeout_seconds,
        max_retries=0,  # retries are owned by app.providers.resilience
        **overrides,
    )
    return client, credential


def create_chat_provider(
    settings: Settings, capabilities: CapabilityResolver, retry: RetryPolicy, **client_kw: Any
) -> AzureOpenAIChatProvider:
    deployment = settings.chat_model_for(ProviderName.AZURE)
    assert deployment is not None
    client, credential = build_client(settings, **client_kw)
    return AzureOpenAIChatProvider(
        client,
        default_model=deployment,
        capabilities=capabilities,
        retry=retry,
        credential=credential,
    )


def create_embedding_provider(
    settings: Settings, retry: RetryPolicy, **client_kw: Any
) -> AzureOpenAIEmbeddingProvider:
    deployment = settings.azure.openai_embedding_deployment
    assert deployment is not None
    client, credential = build_client(settings, **client_kw)
    return AzureOpenAIEmbeddingProvider(
        client, model=deployment, retry=retry, credential=credential
    )
