"""/api/v1/documents and /api/v1/rag with a scripted chat provider, deterministic embeddings,
in-memory document records and Qdrant in local mode."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from app.core.config import ProviderName, Settings
from app.core.exceptions import DatabaseUnavailableError, VectorStoreUnavailableError
from app.integrations.qdrant import QdrantVectorStore
from app.main import create_app
from app.providers.registry import ProviderRegistry
from app.providers.types import Role
from app.rag.prompt import NO_SOURCES_ANSWER
from app.rag.vector_store import VectorChunk, collection_name
from tests.fakes.fake_embeddings import FakeEmbeddingProvider, hashed_vector
from tests.fakes.memory_documents import MemoryDocumentRepository
from tests.fakes.scripted_provider import ScriptedProvider
from tests.pdf import make_pdf
from tests.sse import parse_sse

BASE_ENV = {
    "APP_ENV": "test",
    "AI_PROVIDER": "openai",
    "OPENAI_API_KEY": "k",
    "OPENAI_MODEL": "chat-model",
    "EMBEDDING_PROVIDER": "openai",
    "OPENAI_EMBEDDING_MODEL": "fake-embed",
}

POLICY = """Returns policy

Items can be returned within 30 days of delivery for a full refund.

Shipping

Standard shipping takes 3 to 5 business days. Express shipping takes 1 business day."""

WARRANTY = make_pdf(
    ["Warranty overview", "Tents carry a two year warranty against manufacturing defects."]
)


@pytest.fixture
def provider() -> ScriptedProvider:
    p = ScriptedProvider(ProviderName.OPENAI, default_model="chat-model")
    p.text = "Returns are accepted within 30 days [1]."
    return p


@pytest.fixture
def embeddings() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider(model="fake-embed")


@pytest.fixture
def documents() -> MemoryDocumentRepository:
    return MemoryDocumentRepository()


@pytest.fixture
async def vectors() -> AsyncIterator[QdrantVectorStore]:
    store = QdrantVectorStore(AsyncQdrantClient(location=":memory:"))
    yield store
    await store.aclose()


@pytest.fixture
def make_client(
    make_settings: Callable[..., Settings],
    provider: ScriptedProvider,
    embeddings: FakeEmbeddingProvider,
    documents: MemoryDocumentRepository,
    vectors: QdrantVectorStore,
) -> Callable[..., httpx.AsyncClient]:
    def _make(*, rag: bool = True, **env: str) -> httpx.AsyncClient:
        registry = ProviderRegistry(
            {ProviderName.OPENAI: provider}, default=ProviderName.OPENAI, embedding=embeddings
        )
        app = create_app(
            make_settings(**{**BASE_ENV, **env}),
            registry=registry,
            documents=documents if rag else None,
            vectors=vectors if rag else None,
        )
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    return _make


@pytest.fixture
async def client(make_client: Callable[..., httpx.AsyncClient]) -> AsyncIterator[httpx.AsyncClient]:
    async with make_client() as c:
        yield c


async def upload(
    client: httpx.AsyncClient, name: str, data: bytes, content_type: str = "text/plain"
) -> httpx.Response:
    return await client.post("/api/v1/documents/upload", files={"file": (name, data, content_type)})


def collection(dimension: int = 64, model: str = "fake-embed") -> str:
    return collection_name("nexus_chunks", ProviderName.OPENAI, model, dimension)


# --- upload ---------------------------------------------------------------------------------


async def test_upload_indexes_the_document(
    client: httpx.AsyncClient, embeddings: FakeEmbeddingProvider, vectors: QdrantVectorStore
) -> None:
    r = await upload(client, "policy.md", POLICY.encode(), "application/octet-stream")
    assert r.status_code == 201, r.text
    body = r.json()
    doc = body["document"]
    assert r.headers["location"] == f"/api/v1/documents/{doc['id']}"
    assert body["duplicate"] is False
    assert (doc["filename"], doc["content_type"], doc["page_count"]) == (
        "policy.md",
        "text/markdown",
        None,
    )
    assert doc["size_bytes"] == len(POLICY.encode()) and doc["chunk_count"] == 1
    assert (doc["embedding_provider"], doc["embedding_model"], doc["searchable"]) == (
        "openai",
        "fake-embed",
        True,
    )
    assert body["embedding_usage"]["input_tokens"] > 0
    [(texts, input_type)] = embeddings.calls
    assert input_type == "document" and texts[0].startswith("Returns policy")
    hits = await vectors.search(collection(), hashed_vector("refund", 64), limit=5)
    assert [str(h.document_id) for h in hits] == [doc["id"]]


async def test_long_documents_become_several_chunks(
    make_client: Callable[..., httpx.AsyncClient],
) -> None:
    text = "\n\n".join(f"Section {i}. " + "Lorem ipsum dolor sit amet. " * 12 for i in range(10))
    async with make_client(RAG_CHUNK_SIZE="400", RAG_CHUNK_OVERLAP="50") as c:
        doc = (await upload(c, "long.txt", text.encode())).json()["document"]
    assert doc["chunk_count"] >= 10


async def test_same_file_is_not_indexed_twice(
    client: httpx.AsyncClient, embeddings: FakeEmbeddingProvider
) -> None:
    first = (await upload(client, "policy.md", POLICY.encode())).json()["document"]
    r = await upload(client, "renamed.md", POLICY.encode())
    assert r.status_code == 200
    assert r.json()["duplicate"] is True and r.json()["document"]["id"] == first["id"]
    assert r.json()["embedding_usage"] is None
    assert len(embeddings.calls) == 1


async def test_pdf_upload_keeps_page_numbers(client: httpx.AsyncClient) -> None:
    doc = (await upload(client, "warranty.pdf", WARRANTY, "application/pdf")).json()["document"]
    assert (doc["content_type"], doc["page_count"], doc["chunk_count"]) == ("application/pdf", 2, 2)
    r = await client.post(
        "/api/v1/rag/query", json={"question": "manufacturing defects", "top_k": 1}
    )
    [source] = r.json()["sources"]
    assert source["page"] == 2 and source["filename"] == "warranty.pdf"


async def test_path_in_filename_is_dropped(client: httpx.AsyncClient) -> None:
    doc = (await upload(client, "C:\\Users\\me\\notes.txt", b"Some notes.")).json()["document"]
    assert doc["filename"] == "notes.txt"


@pytest.mark.parametrize(
    ("name", "data", "status", "code"),
    [
        ("image.png", b"\x89PNG", 415, "unsupported_media_type"),
        ("empty.txt", b"", 400, "invalid_request"),
        ("latin1.txt", "café".encode("latin-1"), 422, "document_unreadable"),
        ("scan.pdf", make_pdf([""]), 422, "document_unreadable"),
        ("fake.pdf", b"not a pdf", 422, "document_unreadable"),
    ],
)
async def test_upload_errors(
    client: httpx.AsyncClient,
    embeddings: FakeEmbeddingProvider,
    documents: MemoryDocumentRepository,
    name: str,
    data: bytes,
    status: int,
    code: str,
) -> None:
    r = await upload(client, name, data)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert embeddings.calls == [] and documents.documents == {}


async def test_upload_size_limit(make_client: Callable[..., httpx.AsyncClient]) -> None:
    async with make_client(RAG_MAX_UPLOAD_BYTES="1024") as c:
        r = await upload(c, "big.txt", b"a " * 1000)
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"


async def test_chunk_limit(
    make_client: Callable[..., httpx.AsyncClient], embeddings: FakeEmbeddingProvider
) -> None:
    async with make_client(
        RAG_MAX_CHUNKS_PER_DOCUMENT="2", RAG_CHUNK_SIZE="200", RAG_CHUNK_OVERLAP="0"
    ) as c:
        r = await upload(c, "long.txt", ("word " * 200).encode())
    assert r.status_code == 413 and "chunks" in r.json()["error"]["message"]
    assert embeddings.calls == []


async def test_vector_store_outage_stores_nothing(
    client: httpx.AsyncClient,
    vectors: QdrantVectorStore,
    documents: MemoryDocumentRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def down(*args: object, **kwargs: object) -> None:
        raise VectorStoreUnavailableError("The vector store is unavailable")

    monkeypatch.setattr(vectors, "upsert", down)
    r = await upload(client, "policy.md", POLICY.encode())
    assert r.status_code == 503 and r.json()["error"]["code"] == "vector_store_unavailable"
    assert documents.documents == {}


async def test_database_failure_after_indexing_removes_the_chunks(
    client: httpx.AsyncClient, vectors: QdrantVectorStore, documents: MemoryDocumentRepository
) -> None:
    documents.fail_create_with = DatabaseUnavailableError("The database is unavailable")
    r = await upload(client, "policy.md", POLICY.encode())
    assert r.status_code == 503 and r.json()["error"]["code"] == "database_unavailable"
    assert await vectors.search(collection(), hashed_vector("refund", 64), limit=5) == []


# --- documents ------------------------------------------------------------------------------


async def test_list_get_delete(client: httpx.AsyncClient, vectors: QdrantVectorStore) -> None:
    a = (await upload(client, "a.txt", b"Alpha document about refunds.")).json()["document"]
    b = (await upload(client, "b.txt", b"Beta document about shipping.")).json()["document"]
    listed = (await client.get("/api/v1/documents")).json()
    assert [d["id"] for d in listed] == [b["id"], a["id"]]
    assert [d["id"] for d in (await client.get("/api/v1/documents?limit=1&offset=1")).json()] == [
        a["id"]
    ]
    assert (await client.get(f"/api/v1/documents/{a['id']}")).json() == a

    assert (await client.delete(f"/api/v1/documents/{a['id']}")).status_code == 204
    assert (await client.get(f"/api/v1/documents/{a['id']}")).status_code == 404
    assert (await client.delete(f"/api/v1/documents/{a['id']}")).status_code == 404
    hits = await vectors.search(collection(), hashed_vector("document", 64), limit=5)
    assert [str(h.document_id) for h in hits] == [b["id"]]


async def test_delete_keeps_the_record_if_the_vector_store_is_down(
    client: httpx.AsyncClient, vectors: QdrantVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = (await upload(client, "a.txt", b"Alpha.")).json()["document"]

    async def down(*args: object, **kwargs: object) -> None:
        raise VectorStoreUnavailableError("The vector store is unavailable")

    monkeypatch.setattr(vectors, "delete_document", down)
    assert (await client.delete(f"/api/v1/documents/{doc['id']}")).status_code == 503
    assert (await client.get(f"/api/v1/documents/{doc['id']}")).status_code == 200


async def test_documents_from_another_embedding_model_are_not_searchable(
    make_client: Callable[..., httpx.AsyncClient],
    embeddings: FakeEmbeddingProvider,
    provider: ScriptedProvider,
) -> None:
    async with make_client() as c:
        doc = (await upload(c, "policy.md", POLICY.encode())).json()["document"]
    embeddings.model = "fake-embed-v2"  # the operator switched EMBEDDING model
    async with make_client(OPENAI_EMBEDDING_MODEL="fake-embed-v2") as c:
        listed = (await c.get("/api/v1/documents")).json()
        assert [(d["id"], d["searchable"]) for d in listed] == [(doc["id"], False)]
        r = await c.post("/api/v1/rag/query", json={"question": "refund"})
        assert r.json()["grounded"] is False
        # Uploading again indexes it with the new model.
        again = await upload(c, "policy.md", POLICY.encode())
        assert again.status_code == 201 and again.json()["document"]["searchable"] is True
    assert provider.requests == []


# --- query ----------------------------------------------------------------------------------


async def test_query_answers_with_sources(
    client: httpx.AsyncClient, provider: ScriptedProvider, embeddings: FakeEmbeddingProvider
) -> None:
    doc = (await upload(client, "policy.md", POLICY.encode())).json()["document"]
    await upload(client, "warranty.pdf", WARRANTY, "application/pdf")
    r = await client.post(
        "/api/v1/rag/query",
        json={"question": "How many days do I have to return items for a refund?", "top_k": 2},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Returns are accepted within 30 days [1]."
    assert body["grounded"] is True
    assert (body["provider"], body["model"], body["finish_reason"]) == (
        "openai",
        "chat-model",
        "stop",
    )
    assert body["usage"]["total_tokens"] == 5 and body["embedding_usage"]["input_tokens"] > 0
    first = body["sources"][0]
    assert (first["number"], first["document_id"], first["filename"], first["chunk_index"]) == (
        1,
        doc["id"],
        "policy.md",
        0,
    )
    assert "30 days" in first["text"] and 0 < first["score"] <= 1
    assert [s["number"] for s in body["sources"]] == [1, 2]

    assert embeddings.calls[-1] == (
        ["How many days do I have to return items for a refund?"],
        "query",
    )
    [request] = provider.requests
    system, user = request.messages
    assert system.role == Role.SYSTEM and "square brackets" in system.text
    assert '<source id="1" document="policy.md">' in user.text
    assert user.text.endswith("Question: How many days do I have to return items for a refund?")
    assert request.tools == []


async def test_query_without_documents_does_not_call_the_model(
    client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    r = await client.post("/api/v1/rag/query", json={"question": "Anything?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == NO_SOURCES_ANSWER and body["grounded"] is False
    assert body["sources"] == [] and body["provider"] is None and body["usage"] is None
    assert provider.requests == []


async def test_min_score_filters_weak_matches(
    make_client: Callable[..., httpx.AsyncClient], provider: ScriptedProvider
) -> None:
    async with make_client(RAG_MIN_SCORE="0.99") as c:
        await upload(c, "policy.md", POLICY.encode())
        body = (await c.post("/api/v1/rag/query", json={"question": "refund"})).json()
    assert body["grounded"] is False and provider.requests == []


async def test_query_limited_to_documents(client: httpx.AsyncClient) -> None:
    await upload(client, "policy.md", POLICY.encode())
    warranty = (await upload(client, "w.pdf", WARRANTY, "application/pdf")).json()["document"]
    r = await client.post(
        "/api/v1/rag/query",
        json={"question": "refund within 30 days", "document_ids": [warranty["id"]]},
    )
    assert {s["document_id"] for s in r.json()["sources"]} == {warranty["id"]}


async def test_chunks_without_a_document_record_are_ignored(
    client: httpx.AsyncClient, vectors: QdrantVectorStore, provider: ScriptedProvider
) -> None:
    orphan = VectorChunk(uuid.uuid4(), 0, None, "refund policy", hashed_vector("refund policy", 64))
    await vectors.upsert(collection(), [orphan])
    body = (await client.post("/api/v1/rag/query", json={"question": "refund policy"})).json()
    assert body["sources"] == [] and provider.requests == []


async def test_query_stream(client: httpx.AsyncClient, provider: ScriptedProvider) -> None:
    await upload(client, "policy.md", POLICY.encode())
    provider.stream_items = ["Within ", "30 days [1]."]
    r = await client.post("/api/v1/rag/query", json={"question": "refund days", "stream": True})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["sources", "delta", "delta", "done"]
    sources = events[0][1]
    assert sources["grounded"] is True and sources["sources"][0]["filename"] == "policy.md"
    assert "".join(d["text"] for e, d in events if e == "delta") == "Within 30 days [1]."
    assert events[-1][1]["provider"] == "openai" and events[-1][1]["usage"]["total_tokens"] == 5


async def test_query_stream_without_sources(
    client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    r = await client.post("/api/v1/rag/query", json={"question": "Anything?", "stream": True})
    events = parse_sse(r.text)
    assert events == [
        (
            "sources",
            {"sources": [], "grounded": False, "embedding_usage": events[0][1]["embedding_usage"]},
        ),
        ("delta", {"text": NO_SOURCES_ANSWER}),
        (
            "done",
            {
                "provider": None,
                "model": None,
                "finish_reason": None,
                "usage": None,
                "response_id": None,
            },
        ),
    ]
    assert provider.requests == []


async def test_bad_model_is_rejected_before_embedding(
    client: httpx.AsyncClient, embeddings: FakeEmbeddingProvider
) -> None:
    for stream in (False, True):
        r = await client.post(
            "/api/v1/rag/query", json={"question": "x", "model": "expensive", "stream": stream}
        )
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"
    assert embeddings.calls == []


async def test_vector_store_outage_on_query_is_503(
    client: httpx.AsyncClient, vectors: QdrantVectorStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def down(*args: object, **kwargs: object) -> None:
        raise VectorStoreUnavailableError("The vector store is unavailable")

    monkeypatch.setattr(vectors, "search", down)
    for stream in (False, True):
        r = await client.post("/api/v1/rag/query", json={"question": "x", "stream": stream})
        assert r.status_code == 503 and r.json()["error"]["code"] == "vector_store_unavailable"


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "x", "top_k": 51},
        {"question": "x", "document_ids": []},
        {"question": "x", "extra": 1},
    ],
)
async def test_query_validation(client: httpx.AsyncClient, body: dict[str, object]) -> None:
    assert (await client.post("/api/v1/rag/query", json=body)).status_code == 422


# --- configuration --------------------------------------------------------------------------


async def test_not_configured_is_503(
    make_client: Callable[..., httpx.AsyncClient],
) -> None:
    async with make_client(rag=False) as c:
        for r in (
            await c.post("/api/v1/rag/query", json={"question": "x"}),
            await upload(c, "a.txt", b"a"),
            await c.get("/api/v1/documents"),
        ):
            assert r.status_code == 503
            error = r.json()["error"]
            assert error["code"] == "feature_not_configured"
            assert "QDRANT_URL" in error["message"] and "DATABASE_URL" in error["message"]
