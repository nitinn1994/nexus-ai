"""Document records for RAG: the port and its records (ADR-0004)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from app.core.config import ProviderName


@dataclass(frozen=True)
class NewDocument:
    id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    page_count: int | None
    char_count: int
    chunk_count: int
    embedding_provider: ProviderName
    embedding_model: str
    collection: str


@dataclass(frozen=True)
class Document(NewDocument):
    created_at: datetime


class DocumentExistsError(Exception):
    """The same content is already indexed with this embedding model."""

    def __init__(self, existing: Document) -> None:
        super().__init__("Document already exists")
        self.existing = existing


class DocumentRepository(Protocol):
    async def create(self, document: NewDocument) -> Document:
        """Store a document; raises DocumentExistsError for a duplicate."""

    async def get(self, document_id: uuid.UUID) -> Document | None: ...

    async def get_many(self, document_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, Document]: ...

    async def find(
        self, sha256: str, embedding_provider: ProviderName, embedding_model: str
    ) -> Document | None: ...

    async def list(self, *, limit: int, offset: int = 0) -> list[Document]:
        """Newest first."""

    async def delete(self, document_id: uuid.UUID) -> bool:
        """True if it existed."""
