"""In-memory DocumentRepository. The same contract suite runs against it and PostgreSQL."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

from app.core.config import ProviderName
from app.repositories.documents import Document, DocumentExistsError, NewDocument

START = datetime(2026, 12, 1, tzinfo=UTC)


class MemoryDocumentRepository:
    def __init__(self) -> None:
        self.documents: dict[uuid.UUID, Document] = {}
        self.fail_with: Exception | None = None  # raise from every call (outage simulation)
        self.fail_create_with: Exception | None = None

    def _check(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    async def create(self, document: NewDocument) -> Document:
        self._check()
        if self.fail_create_with is not None:
            raise self.fail_create_with
        existing = await self.find(
            document.sha256, document.embedding_provider, document.embedding_model
        )
        if existing is not None:
            raise DocumentExistsError(existing)
        # Strictly increasing timestamps keep "newest first" deterministic.
        created = START + timedelta(seconds=len(self.documents))
        stored = Document(**asdict(document), created_at=created)
        self.documents[document.id] = stored
        return stored

    async def get(self, document_id: uuid.UUID) -> Document | None:
        self._check()
        return self.documents.get(document_id)

    async def get_many(self, document_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, Document]:
        self._check()
        return {i: self.documents[i] for i in document_ids if i in self.documents}

    async def find(
        self, sha256: str, embedding_provider: ProviderName, embedding_model: str
    ) -> Document | None:
        self._check()
        for d in self.documents.values():
            if (d.sha256, d.embedding_provider, d.embedding_model) == (
                sha256,
                embedding_provider,
                embedding_model,
            ):
                return d
        return None

    async def list(self, *, limit: int, offset: int = 0) -> list[Document]:
        self._check()
        ordered = sorted(self.documents.values(), key=lambda d: (-d.created_at.timestamp(), d.id))
        return ordered[offset : offset + limit]

    async def delete(self, document_id: uuid.UUID) -> bool:
        self._check()
        return self.documents.pop(document_id, None) is not None
