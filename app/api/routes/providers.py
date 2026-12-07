"""/api/v1/providers: what is enabled and what each provider/model can do."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.api.dependencies import FoundryDep, GenerationServiceDep, RegistryDep, SettingsDep
from app.api.errors import ErrorResponse
from app.core.config import ProviderName
from app.core.exceptions import InvalidRequestError, NotFoundError
from app.providers.capabilities import Capability

router = APIRouter(prefix="/api/v1/providers", tags=["providers"])


class ProviderOut(BaseModel):
    name: ProviderName
    is_default: bool
    default_model: str
    allowed_models: list[str]
    capabilities: list[Capability]


class ProvidersResponse(BaseModel):
    default_provider: ProviderName
    embedding_provider: ProviderName | None
    providers: list[ProviderOut]


class CapabilityRow(BaseModel):
    provider: ProviderName
    model: str
    capabilities: dict[Capability, bool]


class CapabilitiesResponse(BaseModel):
    capabilities: list[Capability]
    providers: list[CapabilityRow]


class DeploymentOut(BaseModel):
    name: str
    model_name: str | None
    model_version: str | None
    model_publisher: str | None
    sku: str | None
    capabilities: dict[str, str]


@router.get("", response_model=ProvidersResponse)
async def list_providers(registry: RegistryDep, settings: SettingsDep) -> ProvidersResponse:
    """Enabled chat providers, their default model and model allowlist."""
    return ProvidersResponse(
        default_provider=registry.default_provider,
        embedding_provider=settings.embedding_provider,
        providers=[
            ProviderOut(
                name=info.name,
                is_default=info.is_default,
                default_model=info.default_model,
                allowed_models=settings.allowed_models.get(info.name, []),
                capabilities=sorted(info.capabilities.enabled),
            )
            for info in registry.describe()
        ],
    )


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    responses={400: {"model": ErrorResponse}},
)
async def capabilities(
    service: GenerationServiceDep,
    registry: RegistryDep,
    provider: Annotated[ProviderName | None, Query(description="Only this provider")] = None,
    model: Annotated[
        str | None, Query(max_length=256, description="Resolve for this (allowed) model")
    ] = None,
) -> CapabilitiesResponse:
    """Capability matrix. Capabilities depend on provider *and* model."""
    if model is not None and provider is None:
        raise InvalidRequestError("'model' needs 'provider'")
    names = [provider] if provider else [i.name for i in registry.describe()]
    rows = []
    for name in names:
        target = service.resolve(name, model)
        resolved = target.provider.capabilities(target.model)
        rows.append(
            CapabilityRow(
                provider=name,
                model=target.model,
                capabilities={c: resolved.supports(c) for c in Capability},
            )
        )
    return CapabilitiesResponse(capabilities=list(Capability), providers=rows)


@router.get(
    "/azure/deployments",
    response_model=list[DeploymentOut],
    responses={404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
)
async def azure_deployments(foundry: FoundryDep) -> list[DeploymentOut]:
    """Model deployments in the Microsoft Foundry project (needs AZURE_AI_PROJECT_ENDPOINT)."""
    if foundry is None:
        raise NotFoundError(
            "Microsoft Foundry project is not configured (set AZURE_AI_PROJECT_ENDPOINT)"
        )
    return [
        DeploymentOut(
            name=d.name,
            model_name=d.model_name,
            model_version=d.model_version,
            model_publisher=d.model_publisher,
            sku=d.sku,
            capabilities=d.capabilities,
        )
        for d in await foundry.list_deployments()
    ]
