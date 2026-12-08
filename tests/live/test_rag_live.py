"""RAG with real models: the configured EMBEDDING_PROVIDER and AI_PROVIDER. Opt-in (costs money):

    NEXUS_LIVE_TESTS=1 EMBEDDING_PROVIDER=openai OPENAI_EMBEDDING_MODEL=... \\
        AI_PROVIDER=openai OPENAI_API_KEY=... OPENAI_MODEL=... uv run pytest -m live tests/live

Works with any provider pair (credentials as in .env.example). Qdrant runs in local mode and
document records in memory, so only the AI providers are real. Inputs and outputs are tiny.
"""

from __future__ import annotations

import os
import re
from collections.abc import AsyncIterator

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from app.core.config import load_settings
from app.integrations.qdrant import QdrantVectorStore
from app.main import create_app
from tests.fakes.memory_documents import MemoryDocumentRepository

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("EMBEDDING_PROVIDER"), reason="EMBEDDING_PROVIDER not set"
    ),
]

HANDBOOK = """Nimbus Outfitters staff handbook

Opening hours: the Lakeside store opens at 7:15 on weekdays and 9:40 on weekends.

Parking: staff park in the north lot, row K.

Equipment rental: kayaks must be returned by 18:30 on the day of rental."""


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    vectors = QdrantVectorStore(AsyncQdrantClient(location=":memory:"))
    app = create_app(load_settings(), documents=MemoryDocumentRepository(), vectors=vectors)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120
        ) as c,
    ):
        yield c


async def test_grounded_answer_cites_the_right_source(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("handbook.md", HANDBOOK.encode(), "text/markdown")},
    )
    assert r.status_code == 201, r.text
    question = "When must rented kayaks be returned?"
    body = (
        await client.post(
            "/api/v1/rag/query", json={"question": question, "max_output_tokens": 300}
        )
    ).json()
    assert body["grounded"] is True, body
    assert body["sources"] and body["sources"][0]["filename"] == "handbook.md"
    assert "18:30" in body["answer"] or "6:30" in body["answer"], body["answer"]
    assert re.search(r"\[\d+\]", body["answer"]), body["answer"]  # cites a source number

    events = await client.post(
        "/api/v1/rag/query", json={"question": question, "stream": True, "max_output_tokens": 300}
    )
    assert "event: sources" in events.text and "event: done" in events.text, events.text
