"""Application factory.

Run locally:  uv run uvicorn app.main:create_app --factory --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import __version__
from app.api.errors import register_error_handlers
from app.api.middleware import RequestContextMiddleware
from app.api.routes import ai, chat, health, providers, rag, tools
from app.api.routes import documents as document_routes
from app.core.config import Settings, load_settings
from app.core.logging import configure_logging, get_logger
from app.db.engine import Database
from app.integrations.qdrant import create_vector_store
from app.providers.azure.foundry import FoundryProjectService, create_foundry_service
from app.providers.registry import ProviderRegistry
from app.rag.vector_store import VectorStore
from app.repositories.catalog import CatalogRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.documents import DocumentRepository
from app.repositories.sql_catalog import SqlCatalogRepository
from app.repositories.sql_conversations import SqlConversationRepository
from app.repositories.sql_documents import SqlDocumentRepository
from app.tools.catalog_tools import catalog_tools
from app.tools.registry import ToolRegistry


def create_app(
    settings: Settings | None = None,
    *,
    registry: ProviderRegistry | None = None,
    foundry: FoundryProjectService | None = None,
    conversations: ConversationRepository | None = None,
    catalog: CatalogRepository | None = None,
    documents: DocumentRepository | None = None,
    vectors: VectorStore | None = None,
) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.log_level, json=settings.use_json_logs)
    log = get_logger("app")
    # Built eagerly so misconfigured or unimplemented providers fail at startup, not mid-request.
    registry = registry or ProviderRegistry.from_settings(settings)
    foundry = foundry or create_foundry_service(settings)  # None unless a project is set
    # Conversations need PostgreSQL; without DATABASE_URL the chat endpoints return 503.
    # Creating the engine does not connect, so startup does not depend on the database.
    database: Database | None = None
    if None in (conversations, catalog, documents) and settings.database_url is not None:
        database = Database(
            settings.database_url.get_secret_value(), pool_size=settings.database_pool_size
        )
        conversations = conversations or SqlConversationRepository(database.sessions)
        catalog = catalog or SqlCatalogRepository(database.sessions)
        documents = documents or SqlDocumentRepository(database.sessions)
    # RAG needs Qdrant too (and EMBEDDING_PROVIDER); the client connects lazily as well.
    vectors = vectors or create_vector_store(settings)
    # The sample tools read the demo catalog, so they exist only with a database.
    tool_registry = ToolRegistry(catalog_tools(catalog) if catalog is not None else [])

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        log.info("startup", version=__version__, **settings.redacted())
        yield
        await registry.aclose()
        if foundry is not None:
            await foundry.aclose()
        if vectors is not None:
            await vectors.aclose()
        if database is not None:
            await database.aclose()
        log.info("shutdown")

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
        docs_url=None if settings.app_env == "production" else "/docs",
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.foundry = foundry
    app.state.conversations = conversations
    app.state.tools = tool_registry
    app.state.documents = documents
    app.state.vectors = vectors
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(ai.router)
    app.include_router(providers.router)
    app.include_router(chat.router)
    app.include_router(tools.router)
    app.include_router(document_routes.router)
    app.include_router(rag.router)
    return app
