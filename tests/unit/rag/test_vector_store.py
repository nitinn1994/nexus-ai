"""QdrantVectorStore against qdrant-client's in-process local mode, plus error translation."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import Settings
from app.core.exceptions import VectorStoreUnavailableError
from app.integrations.qdrant import QdrantVectorStore, create_vector_store
from app.rag.vector_store import VectorChunk
from tests.repository.vector_contract import VectorStoreContract


class TestQdrantLocalMode(VectorStoreContract):
    @pytest.fixture
    async def vectors(self) -> AsyncIterator[QdrantVectorStore]:
        store = QdrantVectorStore(AsyncQdrantClient(location=":memory:"))
        yield store
        await store.aclose()

    @pytest.fixture
    def collection(self) -> str:
        return "contract_test_4"


async def test_unreachable_server_is_503() -> None:
    # Nothing listens on port 1; the connection is refused at once.
    store = QdrantVectorStore(
        AsyncQdrantClient(url="http://127.0.0.1:1", timeout=2, check_compatibility=False)
    )
    chunk = VectorChunk(uuid.uuid4(), 0, None, "x", [1.0, 0.0])
    with pytest.raises(VectorStoreUnavailableError):
        await store.search("c", [1.0, 0.0], limit=1)
    with pytest.raises(VectorStoreUnavailableError):
        await store.upsert("c", [chunk])
    with pytest.raises(VectorStoreUnavailableError):
        await store.delete_document("c", uuid.uuid4())
    await store.aclose()


@pytest.mark.parametrize(("status", "translated"), [(500, True), (403, True), (400, False)])
async def test_server_errors(
    status: int, translated: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = AsyncQdrantClient(location=":memory:")

    async def fail(*args: object, **kwargs: object) -> bool:
        raise UnexpectedResponse(status, "error", b"{}", httpx.Headers())

    monkeypatch.setattr(client, "collection_exists", fail)
    store = QdrantVectorStore(client)
    expected = VectorStoreUnavailableError if translated else UnexpectedResponse
    with pytest.raises(expected):
        await store.search("c", [1.0], limit=1)


async def test_concurrent_collection_creation_is_tolerated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = AsyncQdrantClient(location=":memory:")
    first, second = QdrantVectorStore(client), QdrantVectorStore(client)
    doc = uuid.uuid4()
    await first.upsert("shared", [VectorChunk(doc, 0, None, "a", [1.0, 0.0])])
    # The second store has not seen the collection yet; creating it again must not fail.
    second._known.clear()
    real_exists = client.collection_exists
    calls = 0

    async def stale_exists(name: str, **kw: object) -> bool:
        nonlocal calls
        calls += 1
        return False if calls == 1 else await real_exists(name)

    monkeypatch.setattr(client, "collection_exists", stale_exists)
    await second.upsert("shared", [VectorChunk(doc, 1, None, "b", [0.0, 1.0])])
    assert len(await second.search("shared", [1.0, 0.0], limit=5)) == 2


def test_no_store_without_url(settings: Settings) -> None:
    assert settings.qdrant_url is None
    assert create_vector_store(settings) is None
