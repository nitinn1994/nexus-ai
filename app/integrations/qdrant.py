"""Qdrant implementation of the VectorStore port (``qdrant_client.AsyncQdrantClient``).

Point ids are derived from (document id, chunk index), so retrying an upload's upsert
overwrites instead of duplicating. Each point's payload holds the chunk text, so search results
need no second lookup for the text. Connection failures, timeouts and server errors become
503 ``vector_store_unavailable``.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.core.config import Settings
from app.core.exceptions import InvalidRequestError, VectorStoreUnavailableError
from app.core.logging import get_logger
from app.rag.vector_store import ScoredChunk, VectorChunk

log = get_logger(__name__)

UPSERT_BATCH = 64  # points per request; keeps request bodies small with large vectors


def create_vector_store(settings: Settings) -> QdrantVectorStore | None:
    if settings.qdrant_url is None:
        return None
    client = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        timeout=settings.qdrant_timeout_seconds,
        # The version check makes a request when the client is created; skipping it keeps
        # startup independent of Qdrant being up.
        check_compatibility=False,
    )
    return QdrantVectorStore(client)


class QdrantVectorStore:
    def __init__(self, client: AsyncQdrantClient) -> None:
        self._client = client
        self._known: set[str] = set()  # collections known to exist

    async def upsert(self, collection: str, chunks: Sequence[VectorChunk]) -> None:
        if not chunks:
            return
        dimension = len(chunks[0].vector)
        if any(len(c.vector) != dimension for c in chunks):
            raise InvalidRequestError("All vectors in one upsert must have the same dimension")
        async with _translate("upsert"):
            await self._ensure_collection(collection, dimension)
            for start in range(0, len(chunks), UPSERT_BATCH):
                points = [_point(c) for c in chunks[start : start + UPSERT_BATCH]]
                await self._client.upsert(collection, points=points, wait=True)

    async def search(
        self,
        collection: str,
        vector: list[float],
        *,
        limit: int,
        document_ids: Sequence[uuid.UUID] | None = None,
        min_score: float | None = None,
    ) -> list[ScoredChunk]:
        query_filter = None
        if document_ids is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(any=[str(d) for d in document_ids]),
                    )
                ]
            )
        async with _translate("search"):
            if not await self._exists(collection):
                return []
            response = await self._client.query_points(
                collection,
                query=vector,
                query_filter=query_filter,
                limit=limit,
                score_threshold=min_score,
                with_payload=True,
            )
        return [c for p in response.points if (c := _scored(p)) is not None]

    async def delete_document(self, collection: str, document_id: uuid.UUID) -> None:
        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=str(document_id))
                    )
                ]
            )
        )
        async with _translate("delete"):
            if await self._exists(collection):
                await self._client.delete(collection, points_selector=selector, wait=True)

    async def aclose(self) -> None:
        await self._client.close()

    async def _exists(self, collection: str) -> bool:
        if collection in self._known:
            return True
        if await self._client.collection_exists(collection):
            self._known.add(collection)
            return True
        return False

    async def _ensure_collection(self, collection: str, dimension: int) -> None:
        if await self._exists(collection):
            return
        try:
            await self._client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )
        except (UnexpectedResponse, ValueError):
            # Another worker may have created it in the meantime (409 from a server,
            # ValueError from local mode). Anything else is re-raised.
            if not await self._client.collection_exists(collection):
                raise
        await self._client.create_payload_index(
            collection, field_name="document_id", field_schema=models.PayloadSchemaType.KEYWORD
        )
        self._known.add(collection)
        log.info("vector_collection_created", collection=collection, dimension=dimension)


def _point(chunk: VectorChunk) -> models.PointStruct:
    return models.PointStruct(
        id=str(uuid.uuid5(chunk.document_id, str(chunk.index))),
        vector=chunk.vector,
        payload={
            "document_id": str(chunk.document_id),
            "chunk_index": chunk.index,
            "page": chunk.page,
            "text": chunk.text,
        },
    )


def _scored(point: models.ScoredPoint) -> ScoredChunk | None:
    payload: dict[str, Any] = point.payload or {}
    try:
        return ScoredChunk(
            document_id=uuid.UUID(payload["document_id"]),
            index=int(payload["chunk_index"]),
            page=payload.get("page"),
            text=str(payload["text"]),
            score=point.score,
        )
    except (KeyError, TypeError, ValueError):
        log.warning("vector_point_malformed", point_id=str(point.id))
        return None


@asynccontextmanager
async def _translate(operation: str) -> AsyncIterator[None]:
    try:
        yield
    except ResponseHandlingException as exc:  # connection refused, timeout, bad response
        log.warning("vector_store_unavailable", operation=operation, error=type(exc).__name__)
        raise VectorStoreUnavailableError("The vector store is unavailable") from None
    except UnexpectedResponse as exc:
        status = exc.status_code or 0
        if status >= 500 or status in (401, 403):
            log.warning("vector_store_unavailable", operation=operation, status=status)
            raise VectorStoreUnavailableError("The vector store is unavailable") from None
        raise
