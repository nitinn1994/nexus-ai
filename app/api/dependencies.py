"""FastAPI dependency providers. Concrete adapters are wired here (and only here)."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.core.exceptions import FeatureNotConfiguredError
from app.providers.azure.foundry import FoundryProjectService
from app.providers.registry import ProviderRegistry
from app.rag.vector_store import VectorStore
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository
from app.services.chat import ChatService
from app.services.generation import GenerationService
from app.services.rag import RagService
from app.tools.registry import ToolRegistry


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_registry(request: Request) -> ProviderRegistry:
    registry: ProviderRegistry = request.app.state.registry
    return registry


RegistryDep = Annotated[ProviderRegistry, Depends(get_registry)]


def get_generation_service(registry: RegistryDep, settings: SettingsDep) -> GenerationService:
    return GenerationService(registry, settings)


GenerationServiceDep = Annotated[GenerationService, Depends(get_generation_service)]


def get_foundry(request: Request) -> FoundryProjectService | None:
    foundry: FoundryProjectService | None = request.app.state.foundry
    return foundry


FoundryDep = Annotated[FoundryProjectService | None, Depends(get_foundry)]


def get_chat_service(request: Request, generation: GenerationServiceDep) -> ChatService:
    repo: ConversationRepository | None = request.app.state.conversations
    if repo is None:
        raise FeatureNotConfiguredError(
            "Conversations are not available: set DATABASE_URL and run the migrations"
        )
    return ChatService(generation, repo, request.app.state.settings)


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


def get_tool_registry(request: Request) -> ToolRegistry:
    tools: ToolRegistry = request.app.state.tools
    return tools


ToolRegistryDep = Annotated[ToolRegistry, Depends(get_tool_registry)]


def get_rag_service(
    request: Request, registry: RegistryDep, generation: GenerationServiceDep
) -> RagService:
    settings: Settings = request.app.state.settings
    documents: DocumentRepository | None = request.app.state.documents
    vectors: VectorStore | None = request.app.state.vectors
    if documents is None or vectors is None or settings.embedding_provider is None:
        raise FeatureNotConfiguredError(
            "Documents and RAG are not available: set "
            + ", ".join(settings.rag_missing or ["DATABASE_URL", "QDRANT_URL"]),
        )
    return RagService(generation, registry.embedding(), documents, vectors, settings)


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]
