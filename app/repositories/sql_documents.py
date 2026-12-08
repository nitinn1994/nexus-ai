"""PostgreSQL implementation of DocumentRepository."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import asdict

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import ProviderName
from app.db.models import DocumentRow
from app.repositories.db_errors import translate_db_errors
from app.repositories.documents import Document, DocumentExistsError, NewDocument


class SqlDocumentRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def create(self, document: NewDocument) -> Document:
        values = asdict(document)
        values["embedding_provider"] = document.embedding_provider.value
        row = DocumentRow(**values)
        try:
            async with translate_db_errors(), self._sessions() as session, session.begin():
                session.add(row)
        except IntegrityError:
            existing = await self.find(
                document.sha256, document.embedding_provider, document.embedding_model
            )
            if existing is None:  # not the duplicate constraint after all
                raise
            raise DocumentExistsError(existing) from None
        return _document(row)

    async def get(self, document_id: uuid.UUID) -> Document | None:
        async with translate_db_errors(), self._sessions() as session:
            row = await session.get(DocumentRow, document_id)
        return _document(row) if row else None

    async def get_many(self, document_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, Document]:
        if not document_ids:
            return {}
        stmt = select(DocumentRow).where(DocumentRow.id.in_(set(document_ids)))
        async with translate_db_errors(), self._sessions() as session:
            rows = (await session.scalars(stmt)).all()
        return {r.id: _document(r) for r in rows}

    async def find(
        self, sha256: str, embedding_provider: ProviderName, embedding_model: str
    ) -> Document | None:
        stmt = select(DocumentRow).where(
            DocumentRow.sha256 == sha256,
            DocumentRow.embedding_provider == embedding_provider.value,
            DocumentRow.embedding_model == embedding_model,
        )
        async with translate_db_errors(), self._sessions() as session:
            row = (await session.scalars(stmt)).one_or_none()
        return _document(row) if row else None

    async def list(self, *, limit: int, offset: int = 0) -> list[Document]:
        stmt = (
            select(DocumentRow)
            .order_by(DocumentRow.created_at.desc(), DocumentRow.id)
            .limit(limit)
            .offset(offset)
        )
        async with translate_db_errors(), self._sessions() as session:
            rows = (await session.scalars(stmt)).all()
        return [_document(r) for r in rows]

    async def delete(self, document_id: uuid.UUID) -> bool:
        stmt = delete(DocumentRow).where(DocumentRow.id == document_id).returning(DocumentRow.id)
        async with translate_db_errors(), self._sessions() as session, session.begin():
            return (await session.execute(stmt)).scalar_one_or_none() is not None


def _document(row: DocumentRow) -> Document:
    return Document(
        id=row.id,
        filename=row.filename,
        content_type=row.content_type,
        size_bytes=row.size_bytes,
        sha256=row.sha256,
        page_count=row.page_count,
        char_count=row.char_count,
        chunk_count=row.chunk_count,
        embedding_provider=ProviderName(row.embedding_provider),
        embedding_model=row.embedding_model,
        collection=row.collection,
        created_at=row.created_at,
    )
