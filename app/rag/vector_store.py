"""The vector store port (implemented by ``app/integrations/qdrant.py``).

Vectors from different embedding models must never be compared, so each model and dimension
gets its own collection (``collection_name``). PostgreSQL holds the document records and is the
source of truth: a search hit whose document no longer exists there is ignored.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.core.config import ProviderName


@dataclass(frozen=True)
class VectorChunk:
    document_id: uuid.UUID
    index: int
    page: int | None
    text: str
    vector: list[float]


@dataclass(frozen=True)
class ScoredChunk:
    document_id: uuid.UUID
    index: int
    page: int | None
    text: str
    score: float  # cosine similarity, higher is closer


class VectorStore(Protocol):
    async def upsert(self, collection: str, chunks: Sequence[VectorChunk]) -> None:
        """Store chunks, creating the collection (sized from the vectors) if needed."""

    async def search(
        self,
        collection: str,
        vector: list[float],
        *,
        limit: int,
        document_ids: Sequence[uuid.UUID] | None = None,
        min_score: float | None = None,
    ) -> list[ScoredChunk]:
        """Closest chunks, best first. A missing collection has no results."""

    async def delete_document(self, collection: str, document_id: uuid.UUID) -> None:
        """Remove all chunks of a document. Missing collections and documents are fine."""

    async def aclose(self) -> None: ...


_UNSAFE = re.compile(r"[^a-z0-9]+")


def collection_name(prefix: str, provider: ProviderName, model: str, dimension: int) -> str:
    """``<prefix>_<provider>_<model slug>_<hash>_<dimension>``.

    The slug keeps names readable; the short hash of the exact model id keeps two ids that
    slug the same (``a.b`` and ``a-b``) apart.
    """
    slug = _UNSAFE.sub("-", model.lower()).strip("-")[:60]
    digest = hashlib.sha256(model.encode()).hexdigest()[:8]
    return f"{prefix}_{provider.value}_{slug}_{digest}_{dimension}"
