"""The chat API end to end on PostgreSQL (scripted provider, real repository)."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from app.core.config import ProviderName, Settings
from app.db.engine import Database
from app.main import create_app
from app.providers.registry import ProviderRegistry
from app.repositories.sql_catalog import SqlCatalogRepository
from app.repositories.sql_conversations import SqlConversationRepository
from tests.fakes.scripted_provider import ScriptedProvider
from tests.sse import parse_sse

pytestmark = pytest.mark.integration


@pytest.fixture
def provider() -> ScriptedProvider:
    return ScriptedProvider(ProviderName.OPENAI, default_model="gpt-default")


@pytest.fixture
async def client(
    database: Database, provider: ScriptedProvider, make_settings: Callable[..., Settings]
) -> AsyncIterator[httpx.AsyncClient]:
    settings = make_settings(APP_ENV="test", OPENAI_API_KEY="k", OPENAI_MODEL="m")
    registry = ProviderRegistry({ProviderName.OPENAI: provider}, default=ProviderName.OPENAI)
    app = create_app(
        settings,
        registry=registry,
        conversations=SqlConversationRepository(database.sessions),
        catalog=SqlCatalogRepository(database.sessions),
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c


async def test_conversation_lifecycle(
    client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    r = await client.post("/api/v1/chat", json={"content": "Hi", "system": "sys", "title": "T"})
    assert r.status_code == 201, r.text
    cid = r.json()["conversation_id"]

    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "more", "stream": True})
    events = parse_sse(r.text)
    assert events[-1][0] == "done" and events[-1][1]["seq"] == 3

    provider.text = "third"
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "again"})
    assert r.json()["message"]["seq"] == 5
    assert [(m.role.value, m.text) for m in provider.requests[-1].messages] == [
        ("system", "sys"),
        ("user", "Hi"),
        ("assistant", "Hello!"),
        ("user", "more"),
        ("assistant", "Hello"),
        ("user", "again"),
    ]

    body = (await client.get(f"/api/v1/chat/{cid}")).json()
    assert [m["text"] for m in body["messages"]] == [
        "Hi",
        "Hello!",
        "more",
        "Hello",
        "again",
        "third",
    ]
    assert body["updated_at"] >= body["created_at"]

    assert (await client.delete(f"/api/v1/chat/{cid}")).status_code == 204
    assert (await client.get(f"/api/v1/chat/{cid}")).status_code == 404


async def test_concurrent_turns_are_all_stored(client: httpx.AsyncClient) -> None:
    cid = (await client.post("/api/v1/chat", json={"content": "start"})).json()["conversation_id"]
    results = await asyncio.gather(
        *(client.post(f"/api/v1/chat/{cid}/messages", json={"content": f"q{i}"}) for i in range(5))
    )
    assert all(r.status_code == 200 for r in results)
    messages = (await client.get(f"/api/v1/chat/{cid}")).json()["messages"]
    assert [m["seq"] for m in messages] == list(range(12))
    # Each question is immediately followed by its own answer.
    for user_msg, reply in zip(messages[2::2], messages[3::2], strict=True):
        assert user_msg["role"] == "user" and reply["role"] == "assistant"


async def test_unknown_conversation_is_404(client: httpx.AsyncClient) -> None:
    r = await client.post(f"/api/v1/chat/{uuid.uuid4()}/messages", json={"content": "x"})
    assert r.status_code == 404


async def test_chat_with_tools_on_real_catalog(
    database: Database, client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    from app.db import seed
    from tests.fakes.scripted_provider import tool_calls

    async with database.engine.begin() as conn:
        await seed.seed(conn)
    provider.replies = [
        tool_calls(
            ("c1", "calculate_total", {"items": [{"sku": "BAG-10C", "quantity": 2}]}),
            ("c2", "get_order_status", {"order_id": "ORD-1002"}),
        )
    ]
    provider.text = "Done."
    r = await client.post(
        "/api/v1/chat",
        json={"content": "Total and order?", "tools": ["calculate_total", "get_order_status"]},
    )
    assert r.status_code == 201, r.text
    traces = {t["name"]: json.loads(t["result"]) for t in r.json()["tool_calls"]}
    assert traces["calculate_total"]["total"] == "179.98"
    assert traces["get_order_status"]["status"] == "shipped"
    stored = (await client.get(f"/api/v1/chat/{r.json()['conversation_id']}")).json()
    assert [m["role"] for m in stored["messages"]] == ["user", "assistant", "tool", "assistant"]
