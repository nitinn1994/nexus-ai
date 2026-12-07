"""Tool calling through /api/v1/chat (scripted provider, in-memory repositories)."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Callable

import httpx
import pytest

from app.core.config import ProviderName, Settings
from app.main import create_app
from app.providers.capabilities import Capability
from app.providers.registry import ProviderRegistry
from app.providers.types import Message, NamedToolChoice, Role
from tests.fakes.memory_catalog import MemoryCatalogRepository
from tests.fakes.memory_conversations import MemoryConversationRepository
from tests.fakes.scripted_provider import ALL, ScriptedProvider, tool_calls
from tests.sse import parse_sse

BASE_ENV = {"APP_ENV": "test", "AI_PROVIDER": "openai", "OPENAI_API_KEY": "k", "OPENAI_MODEL": "m"}


@pytest.fixture
def provider() -> ScriptedProvider:
    return ScriptedProvider(ProviderName.OPENAI, default_model="gpt-default")


@pytest.fixture
def no_tools_provider() -> ScriptedProvider:
    return ScriptedProvider(
        ProviderName.BEDROCK, default_model="b", capabilities=ALL - {Capability.TOOL_CALLING}
    )


@pytest.fixture
def repo() -> MemoryConversationRepository:
    return MemoryConversationRepository()


@pytest.fixture
def make_client(
    make_settings: Callable[..., Settings],
    provider: ScriptedProvider,
    no_tools_provider: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> Callable[..., httpx.AsyncClient]:
    def _make(*, catalog: bool = True, **env: str) -> httpx.AsyncClient:
        registry = ProviderRegistry(
            {ProviderName.OPENAI: provider, ProviderName.BEDROCK: no_tools_provider},
            default=ProviderName.OPENAI,
        )
        app = create_app(
            make_settings(**{**BASE_ENV, **env}),
            registry=registry,
            conversations=repo,
            catalog=MemoryCatalogRepository() if catalog else None,
        )
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    return _make


@pytest.fixture
async def client(make_client: Callable[..., httpx.AsyncClient]) -> AsyncIterator[httpx.AsyncClient]:
    async with make_client() as c:
        yield c


INVENTORY_CALL = tool_calls(("call_1", "check_inventory", {"sku": "TENT-2P"}), text="Checking.")


async def test_list_tools(client: httpx.AsyncClient) -> None:
    tools = (await client.get("/api/v1/tools")).json()
    assert [t["name"] for t in tools] == [
        "search_products",
        "check_inventory",
        "get_order_status",
        "calculate_total",
    ]
    assert tools[1]["parameters"]["required"] == ["sku"] and tools[1]["sensitive"] is False


async def test_without_database_there_are_no_tools(
    make_client: Callable[..., httpx.AsyncClient],
) -> None:
    async with make_client(catalog=False) as c:
        assert (await c.get("/api/v1/tools")).json() == []


async def test_chat_runs_tools_and_stores_the_exchange(
    client: httpx.AsyncClient, provider: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    provider.replies = [INVENTORY_CALL, Message.assistant("17 in stock.")]
    r = await client.post(
        "/api/v1/chat",
        json={"content": "Is the 2-person tent in stock?", "tools": ["check_inventory"]},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["message"]["text"] == "17 in stock." and body["message"]["seq"] == 3
    assert body["model_calls"] == 2
    assert body["usage"] == {
        "input_tokens": 6,
        "output_tokens": 4,
        "total_tokens": 10,
        "cached_input_tokens": None,
    }
    [trace] = body["tool_calls"]
    assert (trace["id"], trace["name"], trace["arguments"], trace["is_error"]) == (
        "call_1",
        "check_inventory",
        {"sku": "TENT-2P"},
        False,
    )
    assert json.loads(trace["result"])["total_available"] == 17

    # The model saw only the requested tool, then the real result.
    assert [t.name for t in provider.requests[0].tools] == ["check_inventory"]
    stored = repo.messages[uuid.UUID(body["conversation_id"])]
    assert [m.message.role for m in stored] == [
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
        Role.ASSISTANT,
    ]
    assert stored[1].message.tool_calls[0].id == "call_1" and stored[1].usage is not None
    assert stored[2].usage is None and stored[3].provider == ProviderName.OPENAI


async def test_tool_exchange_is_replayed_in_later_turns(
    client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    provider.replies = [INVENTORY_CALL, Message.assistant("17 in stock.")]
    cid = (
        await client.post("/api/v1/chat", json={"content": "Stock?", "tools": ["check_inventory"]})
    ).json()["conversation_id"]
    await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "Thanks"})
    roles = [m.role for m in provider.requests[-1].messages]
    assert roles == [Role.USER, Role.ASSISTANT, Role.TOOL, Role.ASSISTANT, Role.USER]
    # Tools are per turn: this turn did not enable any.
    assert provider.requests[-1].tools == []


async def test_get_shows_tool_messages(
    client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    provider.replies = [INVENTORY_CALL, Message.assistant("Yes.")]
    cid = (
        await client.post("/api/v1/chat", json={"content": "Stock?", "tools": ["check_inventory"]})
    ).json()["conversation_id"]
    messages = (await client.get(f"/api/v1/chat/{cid}")).json()["messages"]
    assert messages[1]["content"][1] == {
        "type": "tool_call",
        "id": "call_1",
        "name": "check_inventory",
        "arguments": {"sku": "TENT-2P"},
    }
    result = messages[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_call_id"] == "call_1"
    assert result["is_error"] is False


async def test_stream_with_tools(
    client: httpx.AsyncClient, provider: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    provider.replies = [INVENTORY_CALL, Message.assistant("17 in stock.")]
    r = await client.post(
        "/api/v1/chat",
        json={"content": "Stock?", "tools": ["check_inventory"], "stream": True},
    )
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["delta", "tool_call", "tool_result", "delta", "done"]
    assert events[1][1] == {
        "id": "call_1",
        "name": "check_inventory",
        "arguments": {"sku": "TENT-2P"},
    }
    result = events[2][1]
    assert result["tool_call_id"] == "call_1" and result["is_error"] is False
    assert json.loads(result["content"])["in_stock"] is True
    done = events[-1][1]
    assert done["model_calls"] == 2 and done["usage"]["total_tokens"] == 10 and done["seq"] == 3
    assert len(repo.messages[uuid.UUID(done["conversation_id"])]) == 4


async def test_tool_choice_is_passed_for_the_first_call(
    client: httpx.AsyncClient, provider: ScriptedProvider
) -> None:
    provider.replies = [INVENTORY_CALL, Message.assistant("ok")]
    r = await client.post(
        "/api/v1/chat",
        json={
            "content": "Stock?",
            "tools": ["check_inventory", "search_products"],
            "tool_choice": {"name": "check_inventory"},
        },
    )
    assert r.status_code == 201
    assert provider.requests[0].tool_choice == NamedToolChoice(name="check_inventory")
    assert provider.requests[1].tool_choice is None


@pytest.mark.parametrize(
    "body",
    [
        {"tool_choice": "required"},
        {"tools": ["check_inventory"], "tool_choice": {"name": "search_products"}},
        {"tools": ["check_inventory"] * 17},
    ],
)
async def test_tool_choice_validation(client: httpx.AsyncClient, body: dict[str, object]) -> None:
    r = await client.post("/api/v1/chat", json={"content": "x", **body})
    assert r.status_code == 422


async def test_unknown_tool_is_400(client: httpx.AsyncClient, provider: ScriptedProvider) -> None:
    r = await client.post("/api/v1/chat", json={"content": "x", "tools": ["rm_rf"]})
    assert r.status_code == 400
    assert r.json()["error"]["details"]["available"] == [
        "calculate_total",
        "check_inventory",
        "get_order_status",
        "search_products",
    ]
    assert provider.requests == []


async def test_provider_without_tool_calling_is_422(
    client: httpx.AsyncClient, no_tools_provider: ScriptedProvider
) -> None:
    for stream in (False, True):
        r = await client.post(
            "/api/v1/chat",
            json={
                "content": "x",
                "provider": "bedrock",
                "tools": ["check_inventory"],
                "stream": stream,
            },
        )
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "capability_not_supported"
    assert no_tools_provider.requests == []


async def test_iteration_limit_is_502_and_stores_nothing(
    make_client: Callable[..., httpx.AsyncClient],
    provider: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> None:
    provider.replies = [INVENTORY_CALL] * 3
    async with make_client(TOOL_MAX_ITERATIONS="2") as c:
        r = await c.post("/api/v1/chat", json={"content": "x", "tools": ["check_inventory"]})
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "tool_iteration_limit"
    assert repo.conversations == {}


async def test_iteration_limit_mid_stream_is_error_event(
    make_client: Callable[..., httpx.AsyncClient],
    provider: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> None:
    provider.replies = [INVENTORY_CALL] * 3
    async with make_client(TOOL_MAX_ITERATIONS="2") as c:
        r = await c.post(
            "/api/v1/chat", json={"content": "x", "tools": ["check_inventory"], "stream": True}
        )
    events = parse_sse(r.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["error"]["code"] == "tool_iteration_limit"
    assert repo.conversations == {}
