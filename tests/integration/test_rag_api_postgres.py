"""Documents and RAG end to end on PostgreSQL (scripted chat provider, deterministic
embeddings, Qdrant in local mode)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from app.core.config import ProviderName, Settings
from app.db.engine import Database
from app.integrations.qdrant import QdrantVectorStore
from app.main import create_app
from app.providers.registry import ProviderRegistry
from app.repositories.sql_documents import SqlDocumentRepository
from tests.fakes.fake_embeddings import FakeEmbeddingProvider
from tests.fakes.scripted_provider import ScriptedProvider
from tests.pdf import make_pdf

pytestmark = pytest.mark.integration


@pytest.fixture
def embeddings() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(model="fake-embed")


@pytest.fixture
async def client(
    database: Database,
    embeddings: FakeEmbeddingProvider,
    make_settings: Callable[..., Settings],
) -> AsyncIterator[httpx.AsyncClient]:
    settings = make_settings(
        APP_ENV="test",
        OPENAI_API_KEY="k",
        OPENAI_MODEL="m",
        EMBEDDING_PROVIDER="openai",
        OPENAI_EMBEDDING_MODEL="fake-embed",
    )
    provider = ScriptedProvider(ProviderName.OPENAI, default_model="m")
    provider.text = "Two years [1]."
    registry = ProviderRegistry(
        {ProviderName.OPENAI: provider}, default=ProviderName.OPENAI, embedding=embeddings
    )
    vectors = QdrantVectorStore(AsyncQdrantClient(location=":memory:"))
    app = create_app(
        settings,
        registry=registry,
        documents=SqlDocumentRepository(database.sessions),
        vectors=vectors,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c
    await vectors.aclose()


def _file(name: str, data: bytes, content_type: str) -> dict[str, tuple[str, bytes, str]]:
    return {"file": (name, data, content_type)}


async def test_upload_query_delete(client: httpx.AsyncClient) -> None:
    pdf = make_pdf(["Warranty", "Tents carry a two year warranty against manufacturing defects."])
    r = await client.post("/api/v1/documents/upload", files=_file("w.pdf", pdf, "application/pdf"))
    assert r.status_code == 201, r.text
    doc = r.json()["document"]
    assert (doc["page_count"], doc["chunk_count"], doc["searchable"]) == (2, 2, True)

    again = await client.post(
        "/api/v1/documents/upload", files=_file("copy.pdf", pdf, "application/pdf")
    )
    assert again.status_code == 200 and again.json()["document"]["id"] == doc["id"]

    answer = (
        await client.post("/api/v1/rag/query", json={"question": "manufacturing defects"})
    ).json()
    assert answer["grounded"] is True and answer["answer"] == "Two years [1]."
    assert answer["sources"][0]["document_id"] == doc["id"]
    assert answer["sources"][0]["page"] == 2

    assert (await client.get("/api/v1/documents")).json()[0]["id"] == doc["id"]
    assert (await client.delete(f"/api/v1/documents/{doc['id']}")).status_code == 204
    after = (await client.post("/api/v1/rag/query", json={"question": "defects"})).json()
    assert after["grounded"] is False and (await client.get("/api/v1/documents")).json() == []


async def test_concurrent_identical_uploads_index_one_document(
    client: httpx.AsyncClient, embeddings: FakeEmbeddingProvider
) -> None:
    data = b"Concurrent upload of the same handbook text."
    responses = await asyncio.gather(
        *(
            client.post("/api/v1/documents/upload", files=_file(f"h{i}.txt", data, "text/plain"))
            for i in range(4)
        )
    )
    ids = {r.json()["document"]["id"] for r in responses}
    assert len(ids) == 1, [r.text for r in responses]
    # Exactly one upload created it; the others got the existing document back.
    assert sorted(r.status_code for r in responses) == [200, 200, 200, 201]
    assert len((await client.get("/api/v1/documents")).json()) == 1
    # Losers of the race removed their chunks: one document's chunk remains searchable.
    sources = (await client.post("/api/v1/rag/query", json={"question": "handbook"})).json()[
        "sources"
    ]
    assert [s["document_id"] for s in sources] == list(ids)
