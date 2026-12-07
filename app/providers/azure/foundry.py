"""Microsoft Foundry project operations (ADR-0005), separate from inference.

Uses ``azure.ai.projects.aio.AIProjectClient`` (azure-ai-projects 2.11):
- ``deployments.list()`` -> ``ModelDeployment`` (name, model_name, model_version,
  model_publisher, capabilities, sku, connection_name)
- ``connections.list(connection_type=...)`` -> ``Connection`` (name, id, type, target,
  is_default). ``connection_type`` takes ``ConnectionType`` values, e.g. ``"CognitiveSearch"``
  for Azure AI Search. Credentials are never requested (``include_credentials`` stays False).

The async azure-core pipeline needs aiohttp (installed through ``azure-core[aio]``).

Optional: only built when ``AZURE_AI_PROJECT_ENDPOINT`` is set. Inference never depends on it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from azure.ai.projects.aio import AIProjectClient
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
    ServiceRequestError,
    ServiceResponseError,
)
from azure.identity.aio import DefaultAzureCredential

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    AppError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.resilience import RetryPolicy, call_provider


@dataclass(frozen=True)
class FoundryDeployment:
    name: str
    model_name: str | None
    model_version: str | None
    model_publisher: str | None
    capabilities: dict[str, str] = field(default_factory=dict)
    sku: str | None = None
    connection_name: str | None = None


@dataclass(frozen=True)
class FoundryConnection:
    name: str
    type: str
    target: str | None
    is_default: bool


def translate_foundry_error(exc: Exception) -> AppError | None:
    if isinstance(exc, ClientAuthenticationError):
        return ProviderAuthError(
            "Microsoft Foundry rejected the credentials (check Entra ID sign-in and the "
            "project role assignment)"
        )
    if isinstance(exc, ResourceNotFoundError):
        return ProviderError("Foundry project or resource not found (check the project endpoint)")
    if isinstance(exc, HttpResponseError):
        status = exc.status_code or 0
        if status in (401, 403):
            return ProviderAuthError("Microsoft Foundry denied access to the project")
        if status == 429:
            return ProviderRateLimitError("Microsoft Foundry rate limit reached")
        if status >= 500:
            return ProviderUnavailableError(f"Microsoft Foundry error (HTTP {status})")
        return ProviderError(f"Unexpected Microsoft Foundry response (HTTP {status})")
    if isinstance(exc, ServiceResponseError):
        return ProviderTimeoutError("Microsoft Foundry did not respond")
    if isinstance(exc, ServiceRequestError):
        return ProviderUnavailableError("Could not connect to Microsoft Foundry")
    return None


class FoundryProjectService:
    """Read-only project operations used for diagnostics and RAG configuration."""

    provider = ProviderName.AZURE

    def __init__(
        self,
        client: AIProjectClient,
        *,
        retry: RetryPolicy,
        credential: DefaultAzureCredential | None = None,
    ) -> None:
        self._client = client
        self._retry = retry
        self._credential = credential

    async def list_deployments(self) -> list[FoundryDeployment]:
        async def call() -> list[FoundryDeployment]:
            return [_deployment(d) async for d in self._client.deployments.list()]

        return await self._call("list_deployments", call)

    async def list_connections(self, connection_type: str | None = None) -> list[FoundryConnection]:
        async def call() -> list[FoundryConnection]:
            pager = self._client.connections.list(connection_type=connection_type)
            return [_connection(c) async for c in pager]

        return await self._call("list_connections", call)

    async def aclose(self) -> None:
        await self._client.close()
        if self._credential is not None:
            await self._credential.close()

    async def _call[R](self, operation: str, fn: Callable[[], Awaitable[R]]) -> R:
        return await call_provider(
            fn,
            policy=self._retry,
            translate=translate_foundry_error,
            provider=self.provider.value,
            operation=f"foundry.{operation}",
        )


def _deployment(d: Any) -> FoundryDeployment:
    sku = getattr(d, "sku", None)
    return FoundryDeployment(
        name=d.name,
        model_name=getattr(d, "model_name", None),
        model_version=getattr(d, "model_version", None),
        model_publisher=getattr(d, "model_publisher", None),
        capabilities=dict(getattr(d, "capabilities", None) or {}),
        sku=getattr(sku, "name", None) if sku is not None else None,
        connection_name=getattr(d, "connection_name", None),
    )


def _connection(c: Any) -> FoundryConnection:
    kind = getattr(c.type, "value", c.type)  # ConnectionType enum, e.g. "CognitiveSearch"
    return FoundryConnection(
        name=c.name, type=str(kind), target=c.target, is_default=bool(c.is_default)
    )


def create_foundry_service(settings: Settings, **client_kw: Any) -> FoundryProjectService | None:
    """Build the service when AZURE_AI_PROJECT_ENDPOINT is set, else None.

    Foundry project APIs accept only Entra ID tokens, so DefaultAzureCredential is always used.
    """
    endpoint = settings.azure.ai_project_endpoint
    if not endpoint:
        return None
    credential = client_kw.pop("credential", None)
    owned: DefaultAzureCredential | None = None
    if credential is None:
        owned = credential = DefaultAzureCredential()
    client = AIProjectClient(endpoint=endpoint, credential=credential, **client_kw)
    retry = RetryPolicy(
        max_attempts=settings.provider_max_attempts,
        timeout_seconds=settings.request_timeout_seconds,
    )
    return FoundryProjectService(client, retry=retry, credential=owned)
