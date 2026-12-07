"""/api/v1/chat behaviour, using a scripted provider and the in-memory repository."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    ConfigurationError,
    DatabaseUnavailableError,
    ProviderUnavailableError,
)
from app.main import create_app
from app.providers.capabilities import Capability, CapabilityPatch
from app.providers.registry import ProviderRegistry
from app.providers.types import Message, Role, TextPart, ToolCallPart
from app.repositories.conversations import NewMessage
from app.repositories.sql_conversations import SqlConversationRepository
from tests.fakes.memory_conversations import MemoryConversationRepository
from tests.fakes.scripted_provider import ALL, ScriptedProvider
from tests.sse import parse_sse

BASE_ENV = {"APP_ENV": "test", "AI_PROVIDER": "openai", "OPENAI_API_KEY": "k", "OPENAI_MODEL": "m"}


@pytest.fixture
def primary() -> ScriptedProvider:
    return ScriptedProvider(ProviderName.OPENAI, default_model="gpt-default")


@pytest.fixture
def secondary() -> ScriptedProvider:
    return ScriptedProvider(
        ProviderName.BEDROCK,
        default_model="claude-default",
        capabilities=ALL,
        overrides={"*-lite": CapabilityPatch(remove=[Capability.IMAGE_INPUT])},
    )


@pytest.fixture
def repo() -> MemoryConversationRepository:
    return MemoryConversationRepository()


@pytest.fixture
def make_client(
    make_settings: Callable[..., Settings],
    primary: ScriptedProvider,
    secondary: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> Callable[..., httpx.AsyncClient]:
    def _make(*, with_repo: bool = True, **env: str) -> httpx.AsyncClient:
        settings = make_settings(**{**BASE_ENV, **env})
        registry = ProviderRegistry(
            {ProviderName.OPENAI: primary, ProviderName.BEDROCK: secondary},
            default=ProviderName.OPENAI,
        )
        app = create_app(settings, registry=registry, conversations=repo if with_repo else None)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    return _make


@pytest.fixture
async def client(make_client: Callable[..., httpx.AsyncClient]) -> AsyncIterator[httpx.AsyncClient]:
    async with make_client() as c:
        yield c


async def start(client: httpx.AsyncClient, **body: Any) -> dict[str, Any]:
    r = await client.post("/api/v1/chat", json={"content": "Hi", **body})
    assert r.status_code == 201, r.text
    data: dict[str, Any] = r.json()
    return data


def sent_texts(provider: ScriptedProvider, index: int = -1) -> list[tuple[str, str]]:
    return [(m.role.value, m.text) for m in provider.requests[index].messages]


# --- starting a conversation ----------------------------------------------------------------


async def test_start_conversation(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    r = await client.post(
        "/api/v1/chat", json={"content": "Hi", "system": "Be brief", "title": "Greeting"}
    )
    assert r.status_code == 201
    body = r.json()
    cid = body["conversation_id"]
    assert r.headers["location"] == f"/api/v1/chat/{cid}"
    msg = body["message"]
    assert msg["role"] == "assistant" and msg["text"] == "Hello!" and msg["seq"] == 1
    assert msg["content"] == [{"type": "text", "text": "Hello!"}]
    assert msg["provider"] == "openai" and msg["model"] == "gpt-default"
    assert msg["finish_reason"] == "stop" and msg["usage"]["total_tokens"] == 5
    assert body["response_id"] == "r-1"

    assert sent_texts(primary) == [("system", "Be brief"), ("user", "Hi")]
    conv = repo.conversations[uuid.UUID(cid)]
    assert (conv.title, conv.system_prompt, conv.provider) == ("Greeting", "Be brief", "openai")
    assert conv.model is None  # default model: follow configuration
    assert [m.message.role for m in repo.messages[conv.id]] == [Role.USER, Role.ASSISTANT]


async def test_failed_first_turn_creates_nothing(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    primary.error = ProviderUnavailableError("down", provider="openai")
    r = await client.post("/api/v1/chat", json={"content": "Hi"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "provider_unavailable"
    assert repo.conversations == {}


async def test_start_with_explicit_allowed_model_pins_it(
    make_client: Callable[..., httpx.AsyncClient],
    primary: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> None:
    async with make_client(ALLOWED_MODELS='{"openai": ["gpt-big"]}') as client:
        body = await start(client, model="gpt-big")
        cid = body["conversation_id"]
        assert repo.conversations[uuid.UUID(cid)].model == "gpt-big"
        await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "again"})
    assert primary.requests[-1].model == "gpt-big"


async def test_model_not_allowed_is_400(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/chat", json={"content": "Hi", "model": "gpt-expensive"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_request"


# --- continuing -----------------------------------------------------------------------------


async def test_reply_sends_history_and_stores_turn(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    cid = (await start(client, system="sys"))["conversation_id"]
    primary.text = "Second answer"
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "And then?"})
    assert r.status_code == 200
    assert r.json()["message"]["seq"] == 3
    assert r.json()["message"]["text"] == "Second answer"
    assert sent_texts(primary) == [
        ("system", "sys"),
        ("user", "Hi"),
        ("assistant", "Hello!"),
        ("user", "And then?"),
    ]
    stored = repo.messages[uuid.UUID(cid)]
    assert [m.message.text for m in stored] == ["Hi", "Hello!", "And then?", "Second answer"]


async def test_reply_uses_conversation_provider_by_default(
    client: httpx.AsyncClient, primary: ScriptedProvider, secondary: ScriptedProvider
) -> None:
    cid = (await start(client, provider="bedrock"))["conversation_id"]
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "more"})
    assert r.json()["message"]["provider"] == "bedrock"
    assert len(secondary.requests) == 2 and primary.requests == []


async def test_provider_can_change_per_turn_with_full_history(
    client: httpx.AsyncClient,
    primary: ScriptedProvider,
    secondary: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> None:
    cid = (await start(client))["conversation_id"]
    r = await client.post(
        f"/api/v1/chat/{cid}/messages", json={"content": "switch", "provider": "bedrock"}
    )
    msg = r.json()["message"]
    assert (msg["provider"], msg["model"]) == ("bedrock", "claude-default")
    assert sent_texts(secondary) == [("user", "Hi"), ("assistant", "Hello!"), ("user", "switch")]
    # The conversation's default provider is unchanged.
    assert repo.conversations[uuid.UUID(cid)].provider == ProviderName.OPENAI


async def test_failed_reply_stores_nothing(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    cid = (await start(client))["conversation_id"]
    primary.error = ProviderUnavailableError("down", provider="openai")
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "x"})
    assert r.status_code == 503
    assert len(repo.messages[uuid.UUID(cid)]) == 2


async def test_unknown_conversation_is_404(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    for stream in (False, True):
        r = await client.post(
            f"/api/v1/chat/{uuid.uuid4()}/messages", json={"content": "x", "stream": stream}
        )
        assert r.status_code == 404
        assert r.json()["error"]["code"] == "not_found"
    assert primary.requests == []


async def test_invalid_conversation_id_is_422(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/chat/not-a-uuid/messages", json={"content": "x"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


async def test_history_is_trimmed_to_whole_recent_turns(
    make_client: Callable[..., httpx.AsyncClient], primary: ScriptedProvider
) -> None:
    async with make_client(CHAT_HISTORY_MAX_MESSAGES="3") as client:
        cid = (await start(client, content="turn 1", system="sys"))["conversation_id"]
        for n in (2, 3):
            await client.post(f"/api/v1/chat/{cid}/messages", json={"content": f"turn {n}"})
    # 4 stored messages; the latest 3 would start with an assistant message, so only the last
    # whole turn is sent. The system prompt is always kept.
    assert sent_texts(primary) == [
        ("system", "sys"),
        ("user", "turn 2"),
        ("assistant", "Hello!"),
        ("user", "turn 3"),
    ]


async def test_unsupported_capability_is_422_and_stores_nothing(
    make_client: Callable[..., httpx.AsyncClient],
    secondary: ScriptedProvider,
    repo: MemoryConversationRepository,
) -> None:
    async with make_client(ALLOWED_MODELS='{"bedrock": ["*-lite"]}') as client:
        cid = (await start(client))["conversation_id"]
        content = [{"type": "text", "text": "what?"}, {"type": "image", "url": "s3://b/a.png"}]
        for stream in (False, True):
            r = await client.post(
                f"/api/v1/chat/{cid}/messages",
                json={
                    "content": content,
                    "provider": "bedrock",
                    "model": "claude-lite",
                    "stream": stream,
                },
            )
            assert r.status_code == 422
            assert r.json()["error"]["code"] == "capability_not_supported"
    assert secondary.requests == []
    assert len(repo.messages[uuid.UUID(cid)]) == 2


async def test_empty_content_is_400(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/chat", json={"content": "   "})
    assert r.status_code == 400


async def test_unknown_field_is_422(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/chat", json={"content": "x", "conversation": "y"})
    assert r.status_code == 422


# --- streaming ------------------------------------------------------------------------------


async def test_stream_new_conversation(
    client: httpx.AsyncClient, repo: MemoryConversationRepository
) -> None:
    r = await client.post("/api/v1/chat", json={"content": "Hi", "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events[:2] == [("delta", {"text": "Hel"}), ("delta", {"text": "lo"})]
    name, done = events[-1]
    assert name == "done"
    cid = uuid.UUID(done["conversation_id"])
    assert r.headers["x-conversation-id"] == str(cid)
    assert done["seq"] == 1 and done["provider"] == "openai" and done["usage"]["total_tokens"] == 5
    stored = repo.messages[cid]
    assert stored[-1].id == done["message_id"]
    assert [m.message.text for m in stored] == ["Hi", "Hello"]


async def test_stream_reply(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    cid = (await start(client))["conversation_id"]
    primary.stream_items = ["A", "B", "C"]
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "more", "stream": True})
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["delta", "delta", "delta", "done"]
    assert events[-1][1]["seq"] == 3
    assert repo.messages[uuid.UUID(cid)][-1].message.text == "ABC"


async def test_stream_failure_mid_way_stores_nothing(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    cid = (await start(client))["conversation_id"]
    primary.stream_items = ["partial", ProviderUnavailableError("gone", provider="openai")]
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "x", "stream": True})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert events[0] == ("delta", {"text": "partial"})
    assert events[-1][0] == "error"
    assert events[-1][1]["error"]["code"] == "provider_unavailable"
    assert len(repo.messages[uuid.UUID(cid)]) == 2


async def test_stream_failure_before_first_event_is_json(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    primary.error = ProviderUnavailableError("down", provider="openai")
    r = await client.post("/api/v1/chat", json={"content": "Hi", "stream": True})
    assert r.status_code == 503
    assert r.headers["content-type"].startswith("application/json")
    assert repo.conversations == {}


async def test_stream_save_failure_is_error_event(
    client: httpx.AsyncClient, repo: MemoryConversationRepository
) -> None:
    cid = (await start(client))["conversation_id"]

    async def broken_append(*_: Any, **__: Any) -> Any:
        raise DatabaseUnavailableError("The database is unavailable")

    repo.append = broken_append  # type: ignore[method-assign]
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "x", "stream": True})
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["delta", "delta", "error"]
    assert events[-1][1]["error"]["code"] == "database_unavailable"


# --- reading and deleting -------------------------------------------------------------------


async def test_get_conversation_with_paging(client: httpx.AsyncClient) -> None:
    cid = (await start(client, title="T", system="S"))["conversation_id"]
    for n in range(2):
        await client.post(f"/api/v1/chat/{cid}/messages", json={"content": f"q{n}"})

    r = await client.get(f"/api/v1/chat/{cid}")
    assert r.status_code == 200
    body = r.json()
    assert (body["title"], body["system"], body["provider"], body["model"]) == (
        "T",
        "S",
        "openai",
        None,
    )
    assert [m["seq"] for m in body["messages"]] == [0, 1, 2, 3, 4, 5]
    assert body["has_more"] is False
    assert body["messages"][0]["role"] == "user" and body["messages"][0]["usage"] is None

    page = (await client.get(f"/api/v1/chat/{cid}", params={"limit": 4})).json()
    assert [m["seq"] for m in page["messages"]] == [2, 3, 4, 5] and page["has_more"] is True
    older = (await client.get(f"/api/v1/chat/{cid}", params={"limit": 4, "before": 2})).json()
    assert [m["seq"] for m in older["messages"]] == [0, 1] and older["has_more"] is False


async def test_get_does_not_expose_provider_round_trip_data(
    client: httpx.AsyncClient, repo: MemoryConversationRepository
) -> None:
    cid = uuid.UUID((await start(client))["conversation_id"])
    call = ToolCallPart(
        id="c1", name="lookup", arguments={"q": 1}, provider_data={"vertex.thought_signature": "U0"}
    )
    await repo.append(
        cid,
        [NewMessage(message=Message(role=Role.ASSISTANT, parts=[TextPart(text="t"), call]))],
    )
    r = await client.get(f"/api/v1/chat/{cid}")
    last = r.json()["messages"][-1]
    assert last["content"][1] == {
        "type": "tool_call",
        "id": "c1",
        "name": "lookup",
        "arguments": {"q": 1},
    }
    assert "thought_signature" not in r.text and "provider_data" not in r.text


async def test_get_unknown_is_404(client: httpx.AsyncClient) -> None:
    r = await client.get(f"/api/v1/chat/{uuid.uuid4()}")
    assert r.status_code == 404


async def test_delete(client: httpx.AsyncClient, repo: MemoryConversationRepository) -> None:
    cid = (await start(client))["conversation_id"]
    r = await client.delete(f"/api/v1/chat/{cid}")
    assert r.status_code == 204 and r.content == b""
    assert repo.conversations == {}
    assert (await client.delete(f"/api/v1/chat/{cid}")).status_code == 404
    assert (await client.get(f"/api/v1/chat/{cid}")).status_code == 404


# --- availability ---------------------------------------------------------------------------


async def test_without_database_chat_is_503_and_generation_still_works(
    make_client: Callable[..., httpx.AsyncClient],
) -> None:
    async with make_client(with_repo=False) as client:
        r = await client.post("/api/v1/chat", json={"content": "Hi"})
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "feature_not_configured"
        assert "DATABASE_URL" in r.json()["error"]["message"]
        assert (await client.get(f"/api/v1/chat/{uuid.uuid4()}")).status_code == 503
        ok = await client.post("/api/v1/ai/generate", json={"prompt": "Hi"})
        assert ok.status_code == 200


async def test_database_outage_is_503(
    client: httpx.AsyncClient, primary: ScriptedProvider, repo: MemoryConversationRepository
) -> None:
    cid = (await start(client))["conversation_id"]
    repo.fail_with = DatabaseUnavailableError("The database is unavailable")
    r = await client.post(f"/api/v1/chat/{cid}/messages", json={"content": "x"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "database_unavailable"
    assert len(primary.requests) == 1  # the provider was not called


async def test_database_url_wires_sql_repository(make_settings: Callable[..., Settings]) -> None:
    """Wiring only: creating the engine does not connect, so no database is needed here."""
    settings = make_settings(**BASE_ENV, DATABASE_URL="postgresql://u:p@127.0.0.1:9/db")
    assert isinstance(create_app(settings).state.conversations, SqlConversationRepository)


async def test_unsupported_database_driver_fails_at_startup(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(**BASE_ENV, DATABASE_URL="postgresql+asyncpg://u:p@h/db")
    with pytest.raises(ConfigurationError, match="psycopg"):
        create_app(settings)
