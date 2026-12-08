"""The VectorStore contract against a real Qdrant server.

    NEXUS_TEST_QDRANT_URL=http://127.0.0.1:6333 uv run pytest -m integration

Each test uses its own collection and deletes it afterwards.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator

import pytest
from qdrant_client import AsyncQdrantClient

from app.integrations.qdrant import QdrantVectorStore
from tests.repository.vector_contract import VectorStoreContract

pytestmark = pytest.mark.integration

ENV = "NEXUS_TEST_QDRANT_URL"


@pytest.fixture
async def qdrant() -> AsyncIterator[AsyncQdrantClient]:
    url = os.environ.get(ENV)
    if not url:
        pytest.skip(f"set {ENV} to run Qdrant server integration tests")
    client = AsyncQdrantClient(url=url, timeout=10, check_compatibility=False)
    yield client
    await client.close()


class TestQdrantServer(VectorStoreContract):
    @pytest.fixture
    async def collection(self, qdrant: AsyncQdrantClient) -> AsyncIterator[str]:
        name = f"nexus_test_{uuid.uuid4().hex[:12]}"
        yield name
        if await qdrant.collection_exists(name):
            await qdrant.delete_collection(name)

    @pytest.fixture
    def vectors(self, qdrant: AsyncQdrantClient) -> QdrantVectorStore:
        return QdrantVectorStore(qdrant)
