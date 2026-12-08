"""VectorStore contract (Qdrant local mode in unit tests, a Qdrant server in integration)."""

from __future__ import annotations

import uuid

import pytest

from app.core.exceptions import InvalidRequestError
from app.rag.vector_store import VectorChunk, VectorStore

COLLECTION = "contract_test_4"


def chunk(document_id: uuid.UUID, index: int, vector: list[float], **kw: object) -> VectorChunk:
    return VectorChunk(
        document_id=document_id,
        index=index,
        page=kw.get("page"),  # type: ignore[arg-type]
        text=str(kw.get("text", f"chunk {index}")),
        vector=vector,
    )


class VectorStoreContract:
    """Subclasses provide a ``vectors`` fixture with no collections (or a fresh prefix)
    and a ``collection`` fixture naming a collection that does not exist yet."""

    async def test_search_returns_closest_first_with_payload(
        self, vectors: VectorStore, collection: str
    ) -> None:
        doc = uuid.uuid4()
        await vectors.upsert(
            collection,
            [
                chunk(doc, 0, [1, 0, 0, 0], page=2, text="east"),
                chunk(doc, 1, [0, 1, 0, 0], text="north"),
                chunk(doc, 2, [0.9, 0.1, 0, 0], text="mostly east"),
            ],
        )
        hits = await vectors.search(collection, [1, 0, 0, 0], limit=2)
        assert [(h.text, h.index, h.page, h.document_id) for h in hits] == [
            ("east", 0, 2, doc),
            ("mostly east", 2, None, doc),
        ]
        assert hits[0].score == pytest.approx(1.0) and hits[0].score > hits[1].score

    async def test_missing_collection(self, vectors: VectorStore, collection: str) -> None:
        assert await vectors.search(collection, [1, 0, 0, 0], limit=3) == []
        await vectors.delete_document(collection, uuid.uuid4())  # no error

    async def test_filter_by_documents_and_min_score(
        self, vectors: VectorStore, collection: str
    ) -> None:
        a, b = uuid.uuid4(), uuid.uuid4()
        await vectors.upsert(collection, [chunk(a, 0, [1, 0, 0, 0]), chunk(b, 0, [0.7, 0.7, 0, 0])])
        only_b = await vectors.search(collection, [1, 0, 0, 0], limit=5, document_ids=[b])
        assert [h.document_id for h in only_b] == [b]
        assert await vectors.search(collection, [1, 0, 0, 0], limit=5, document_ids=[]) == []
        close = await vectors.search(collection, [1, 0, 0, 0], limit=5, min_score=0.9)
        assert [h.document_id for h in close] == [a]

    async def test_upsert_is_idempotent_and_delete_is_per_document(
        self, vectors: VectorStore, collection: str
    ) -> None:
        a, b = uuid.uuid4(), uuid.uuid4()
        chunks = [chunk(a, i, [1, i, 0, 0]) for i in range(3)]
        await vectors.upsert(collection, chunks)
        await vectors.upsert(collection, chunks)  # a retried upload overwrites
        await vectors.upsert(collection, [chunk(b, 0, [1, 0, 0, 0])])
        assert len(await vectors.search(collection, [1, 0, 0, 0], limit=10)) == 4
        await vectors.delete_document(collection, a)
        remaining = await vectors.search(collection, [1, 0, 0, 0], limit=10)
        assert [h.document_id for h in remaining] == [b]

    async def test_many_chunks_in_batches(self, vectors: VectorStore, collection: str) -> None:
        doc = uuid.uuid4()
        await vectors.upsert(collection, [chunk(doc, i, [1, i / 200, 0, 0]) for i in range(150)])
        assert len(await vectors.search(collection, [1, 0, 0, 0], limit=200)) == 150

    async def test_vectors_must_share_a_dimension(
        self, vectors: VectorStore, collection: str
    ) -> None:
        doc = uuid.uuid4()
        with pytest.raises(InvalidRequestError):
            await vectors.upsert(collection, [chunk(doc, 0, [1, 0, 0, 0]), chunk(doc, 1, [1, 0])])
