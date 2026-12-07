"""The HTTP API behaves the same on every provider (real adapters, faked SDK transports)."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from app.core.config import Settings
from app.main import create_app
from app.providers.capabilities import Capability
from app.providers.registry import ProviderRegistry
from tests.contract.harness import HARNESSES, ProviderHarness
from tests.fakes.memory_conversations import MemoryConversationRepository
from tests.sse import parse_sse

ENV = {"APP_ENV": "test", "AI_PROVIDER": "openai", "OPENAI_API_KEY": "k", "OPENAI_MODEL": "m"}


@pytest.fixture(params=HARNESSES, ids=lambda h: h.name.value)
def harness(request: pytest.FixtureRequest) -> ProviderHarness:
    h: ProviderHarness = request.param()
    return h


@pytest.fixture
def api(
    harness: ProviderHarness, make_settings: Callable[..., Settings]
) -> Callable[..., httpx.AsyncClient]:
    repo = MemoryConversationRepository()  # shared by all clients of one test
    settings = make_settings(**ENV)

    def _client(
        *, remove: frozenset[Capability] = frozenset(), max_attempts: int = 1
    ) -> httpx.AsyncClient:
        provider = harness.make(remove=remove, max_attempts=max_attempts)
        registry = ProviderRegistry({harness.name: provider}, default=harness.name)
        app = create_app(settings, registry=registry, foundry=None, conversations=repo)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    return _client


async def test_generate(harness: ProviderHarness, api: Callable[..., httpx.AsyncClient]) -> None:
    harness.add_text("Hi there", input_tokens=7, output_tokens=2)
    async with api() as c:
        r = await c.post("/api/v1/ai/generate", json={"prompt": "Hello", "system": "Be nice"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["provider"], body["text"], body["finish_reason"]) == (
        harness.name.value,
        "Hi there",
        "stop",
    )
    assert (body["usage"]["input_tokens"], body["usage"]["output_tokens"]) == (7, 2)


async def test_stream(harness: ProviderHarness, api: Callable[..., httpx.AsyncClient]) -> None:
    harness.add_stream_text(["Hel", "lo", "!"])
    async with api() as c:
        r = await c.post("/api/v1/ai/stream", json={"prompt": "Hello"})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert "".join(data["text"] for name, data in events if name == "delta") == "Hello!"
    name, done = events[-1]
    assert name == "done"
    assert (done["provider"], done["finish_reason"]) == (harness.name.value, "stop")


async def test_structured(harness: ProviderHarness, api: Callable[..., httpx.AsyncClient]) -> None:
    harness.add_structured(
        json.dumps({"sentiment": "positive", "confidence": 0.9, "rationale": "Praise"})
    )
    async with api() as c:
        r = await c.post(
            "/api/v1/ai/structured",
            json={"prompt": "I love it", "schema_name": "sentiment_analysis"},
        )
    assert r.status_code == 200, r.text
    assert r.json()["output"] == {"sentiment": "positive", "confidence": 0.9, "rationale": "Praise"}
    assert r.json()["provider"] == harness.name.value


@pytest.mark.parametrize(
    ("capability", "path", "body"),
    [
        (Capability.STRUCTURED_OUTPUT, "structured", {"schema_name": "ticket_triage"}),
        (Capability.STREAMING, "stream", {}),
        (
            Capability.IMAGE_INPUT,
            "generate",
            {
                "prompt": None,
                "messages": [
                    {"role": "user", "content": [{"type": "image", "url": "https://x/y.png"}]}
                ],
            },
        ),
    ],
)
async def test_unsupported_capability_is_422_without_provider_call(
    harness: ProviderHarness,
    api: Callable[..., httpx.AsyncClient],
    capability: Capability,
    path: str,
    body: dict[str, object],
) -> None:
    payload = {"prompt": "Hello", **body}
    payload = {k: v for k, v in payload.items() if v is not None}
    async with api(remove=frozenset({capability})) as c:
        r = await c.post(f"/api/v1/ai/{path}", json=payload)
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "capability_not_supported"
    assert error["details"]["missing"] == [capability.value]
    assert harness.request_count == 0


async def test_auth_error(harness: ProviderHarness, api: Callable[..., httpx.AsyncClient]) -> None:
    harness.add_auth_error()
    async with api(max_attempts=3) as c:
        r = await c.post("/api/v1/ai/generate", json={"prompt": "Hello"})
    assert r.status_code == 502
    error = r.json()["error"]
    assert error["provider"] == harness.name.value
    assert error["code"] == "provider_auth_error"
    assert harness.request_count == 1


async def test_rate_limit_on_stream_open_is_json_429(
    harness: ProviderHarness, api: Callable[..., httpx.AsyncClient]
) -> None:
    harness.add_rate_limit()
    async with api(max_attempts=1) as c:
        r = await c.post("/api/v1/ai/stream", json={"prompt": "Hello"})
    assert r.status_code == 429
    assert r.headers["content-type"] == "application/json"
    assert r.json()["error"]["provider"] == harness.name.value


async def test_chat_multi_turn(
    harness: ProviderHarness, api: Callable[..., httpx.AsyncClient]
) -> None:
    """Stored history is sent back in each provider's own format, in order."""
    harness.add_text("Paris.", input_tokens=5, output_tokens=1)
    harness.add_stream_text(["About 2.1 ", "million."])
    harness.add_text("You asked about Paris.", input_tokens=9, output_tokens=5)
    async with api() as c:
        r = await c.post("/api/v1/chat", json={"content": "Capital of France?", "system": "Short"})
        assert r.status_code == 201, r.text
        cid = r.json()["conversation_id"]
        assert r.json()["message"]["provider"] == harness.name.value

        r = await c.post(
            f"/api/v1/chat/{cid}/messages", json={"content": "Population?", "stream": True}
        )
        assert parse_sse(r.text)[-1][0] == "done"
        assert harness.last_request_transcript() == [
            ("user", "Capital of France?"),
            ("assistant", "Paris."),
            ("user", "Population?"),
        ]

        r = await c.post(f"/api/v1/chat/{cid}/messages", json={"content": "What did I ask?"})
        assert r.json()["message"]["text"] == "You asked about Paris."
        assert harness.last_request_transcript() == [
            ("user", "Capital of France?"),
            ("assistant", "Paris."),
            ("user", "Population?"),
            ("assistant", "About 2.1 million."),
            ("user", "What did I ask?"),
        ]
        history = (await c.get(f"/api/v1/chat/{cid}")).json()["messages"]
    assert [m["text"] for m in history][-2:] == ["What did I ask?", "You asked about Paris."]
    assert history[-1]["usage"]["input_tokens"] == 9
