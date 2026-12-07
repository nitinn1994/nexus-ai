"""/api/v1/ai and /api/v1/providers behaviour, using a scripted in-memory provider."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from app.core.config import ProviderName, Settings
from app.core.exceptions import ProviderRateLimitError, ProviderUnavailableError
from app.main import create_app
from app.providers.azure.foundry import FoundryDeployment
from app.providers.capabilities import Capability, CapabilityPatch
from app.providers.registry import ProviderRegistry
from app.providers.types import Role
from tests.fakes.scripted_provider import ALL, ScriptedProvider
from tests.sse import parse_sse

BASE_ENV = {"APP_ENV": "test", "AI_PROVIDER": "openai", "OPENAI_API_KEY": "k", "OPENAI_MODEL": "m"}


class FakeFoundry:
    def __init__(self) -> None:
        self.closed = False

    async def list_deployments(self) -> list[FoundryDeployment]:
        return [FoundryDeployment("gpt", "gpt-4.1", "2025-04-14", "OpenAI", {}, "Standard")]

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def primary() -> ScriptedProvider:
    return ScriptedProvider(ProviderName.OPENAI, default_model="gpt-default")


@pytest.fixture
def secondary() -> ScriptedProvider:
    return ScriptedProvider(
        ProviderName.BEDROCK,
        default_model="claude-default",
        capabilities=ALL - {Capability.STRUCTURED_OUTPUT},
        overrides={"*-lite": CapabilityPatch(remove=[Capability.IMAGE_INPUT])},
    )


@pytest.fixture
def make_client(
    make_settings: Callable[..., Settings],
    primary: ScriptedProvider,
    secondary: ScriptedProvider,
) -> Callable[..., Any]:
    def _make(foundry: Any = None, **env: str) -> httpx.AsyncClient:
        settings = make_settings(**{**BASE_ENV, **env})
        registry = ProviderRegistry(
            {ProviderName.OPENAI: primary, ProviderName.BEDROCK: secondary},
            default=ProviderName.OPENAI,
        )
        app = create_app(settings, registry=registry, foundry=foundry)
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")

    return _make


@pytest.fixture
async def client(make_client: Callable[..., httpx.AsyncClient]) -> AsyncIterator[httpx.AsyncClient]:
    async with make_client() as c:
        yield c


# --- /generate ------------------------------------------------------------------------------


async def test_generate_with_prompt(client: httpx.AsyncClient, primary: ScriptedProvider) -> None:
    r = await client.post(
        "/api/v1/ai/generate",
        json={"prompt": "Hi", "system": "Be brief.", "temperature": 0.2, "max_output_tokens": 50},
    )
    assert r.status_code == 200
    assert r.json() == {
        "provider": "openai",
        "model": "gpt-default",
        "text": "Hello!",
        "finish_reason": "stop",
        "usage": {
            "input_tokens": 3,
            "output_tokens": 2,
            "total_tokens": 5,
            "cached_input_tokens": None,
        },
        "response_id": "r-1",
    }
    [request] = primary.requests
    assert [m.role for m in request.messages] == [Role.SYSTEM, Role.USER]
    assert (request.temperature, request.max_output_tokens, request.model) == (
        0.2,
        50,
        "gpt-default",
    )


async def test_generate_with_messages_and_image(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    r = await client.post(
        "/api/v1/ai/generate",
        json={
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image", "url": "https://example.com/a.png"},
                    ],
                },
            ]
        },
    )
    assert r.status_code == 200
    assert primary.requests[0].has_images


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt": "a", "messages": [{"role": "user", "content": "b"}]},
        {"prompt": ""},
        {"prompt": "a", "temperature": 3},
        {"prompt": "a", "unexpected": 1},
        {"messages": []},
        {"messages": [{"role": "tool", "content": "x"}]},
    ],
)
async def test_generate_validation_errors(client: httpx.AsyncClient, body: dict[str, Any]) -> None:
    r = await client.post("/api/v1/ai/generate", json=body)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"


async def test_image_in_system_message_is_invalid_request(client: httpx.AsyncClient) -> None:
    r = await client.post(
        "/api/v1/ai/generate",
        json={
            "messages": [
                {"role": "system", "content": [{"type": "image", "url": "https://x/y.png"}]},
                {"role": "user", "content": "Hi"},
            ]
        },
    )
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_request"


async def test_provider_selection(client: httpx.AsyncClient, secondary: ScriptedProvider) -> None:
    r = await client.post("/api/v1/ai/generate", json={"prompt": "Hi", "provider": "bedrock"})
    assert r.status_code == 200
    assert (r.json()["provider"], r.json()["model"]) == ("bedrock", "claude-default")
    assert len(secondary.requests) == 1


async def test_disabled_provider_is_rejected(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/ai/generate", json={"prompt": "Hi", "provider": "vertex"})
    assert r.status_code == 400
    assert r.json()["error"]["details"]["enabled"] == ["openai", "bedrock"]


async def test_model_override_requires_allowlist(
    make_client: Callable[..., httpx.AsyncClient], primary: ScriptedProvider
) -> None:
    async with make_client(ALLOWED_MODELS='{"openai": ["gpt-mini*"]}') as c:
        ok = await c.post("/api/v1/ai/generate", json={"prompt": "Hi", "model": "gpt-mini-2"})
        default = await c.post("/api/v1/ai/generate", json={"prompt": "Hi", "model": "gpt-default"})
        denied = await c.post("/api/v1/ai/generate", json={"prompt": "Hi", "model": "gpt-huge"})
    assert ok.status_code == 200 and ok.json()["model"] == "gpt-mini-2"
    assert default.status_code == 200
    assert denied.status_code == 400
    assert denied.json()["error"]["details"] == {
        "default_model": "gpt-default",
        "allowed": ["gpt-mini*"],
    }
    assert [r.model for r in primary.requests] == ["gpt-mini-2", "gpt-default"]


async def test_missing_capability_is_422_and_provider_not_called(
    client: httpx.AsyncClient, secondary: ScriptedProvider
) -> None:
    r = await client.post(
        "/api/v1/ai/structured",
        json={"prompt": "I love it", "schema_name": "sentiment_analysis", "provider": "bedrock"},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "capability_not_supported"
    assert r.json()["error"]["details"]["missing"] == ["structured_output"]
    assert secondary.requests == []


async def test_provider_errors_use_the_envelope(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    primary.error = ProviderRateLimitError("Slow down", retry_after=2.0)
    r = await client.post("/api/v1/ai/generate", json={"prompt": "Hi"})
    assert r.status_code == 429
    assert r.headers["retry-after"] == "2"
    assert r.json()["error"]["provider"] == "openai"
    assert r.json()["error"]["request_id"] == r.headers["x-request-id"]


# --- /stream --------------------------------------------------------------------------------


async def test_stream_sse(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/v1/ai/stream", json={"prompt": "Hi"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    events = parse_sse(r.text)
    assert events == [
        ("delta", {"text": "Hel"}),
        ("delta", {"text": "lo"}),
        (
            "done",
            {
                "provider": "openai",
                "model": "gpt-default",
                "finish_reason": "stop",
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "total_tokens": 5,
                    "cached_input_tokens": None,
                },
                "response_id": "r-1",
            },
        ),
    ]


async def test_stream_errors_before_first_event_are_json(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    primary.error = ProviderUnavailableError("down")
    r = await client.post("/api/v1/ai/stream", json={"prompt": "Hi"})
    assert r.status_code == 503
    assert r.headers["content-type"] == "application/json"
    assert r.json()["error"]["code"] == "provider_unavailable"


async def test_stream_capability_error_is_json(
    make_client: Callable[..., httpx.AsyncClient], primary: ScriptedProvider
) -> None:
    primary._capabilities = primary._capabilities.__class__(
        ProviderName.OPENAI, ALL - {Capability.STREAMING}, {}
    )
    async with make_client() as c:
        r = await c.post("/api/v1/ai/stream", json={"prompt": "Hi"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "capability_not_supported"


async def test_mid_stream_error_becomes_error_event(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    primary.stream_items = ["Hel", ProviderRateLimitError("too many tokens")]
    r = await client.post("/api/v1/ai/stream", json={"prompt": "Hi"})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert events[0] == ("delta", {"text": "Hel"})
    name, payload = events[-1]
    assert name == "error"
    assert payload["error"]["code"] == "provider_rate_limited"
    assert payload["error"]["provider"] == "openai"
    assert payload["error"]["request_id"] == r.headers["x-request-id"]


async def test_unexpected_mid_stream_error_is_not_leaked(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    primary.stream_items = ["Hel", RuntimeError("secret internal detail")]
    r = await client.post("/api/v1/ai/stream", json={"prompt": "Hi"})
    name, payload = parse_sse(r.text)[-1]
    assert name == "error"
    assert payload["error"]["code"] == "internal_error"
    assert "secret" not in r.text


# --- /structured ----------------------------------------------------------------------------


async def test_structured_output(client: httpx.AsyncClient, primary: ScriptedProvider) -> None:
    primary.text = json.dumps(
        {"category": "order", "priority": "high", "summary": "Late parcel", "needs_human": False}
    )
    r = await client.post(
        "/api/v1/ai/structured",
        json={"prompt": "Where is my parcel?!", "schema_name": "ticket_triage"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["schema_name"] == "ticket_triage"
    assert body["output"]["priority"] == "high"
    assert body["provider"] == "openai"


async def test_structured_invalid_model_output_is_502(
    client: httpx.AsyncClient, primary: ScriptedProvider
) -> None:
    primary.text = '{"sentiment": "ecstatic", "confidence": 2, "rationale": "x"}'
    r = await client.post(
        "/api/v1/ai/structured", json={"prompt": "x", "schema_name": "sentiment_analysis"}
    )
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "invalid_model_output"


async def test_unknown_schema_is_404(client: httpx.AsyncClient, primary: ScriptedProvider) -> None:
    r = await client.post("/api/v1/ai/structured", json={"prompt": "x", "schema_name": "nope"})
    assert r.status_code == 404
    assert "ticket_triage" in r.json()["error"]["details"]["available"]
    assert primary.requests == []


async def test_schemas_are_listed_and_strict(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/v1/ai/schemas")
    assert r.status_code == 200
    schemas = r.json()
    assert set(schemas) == {"sentiment_analysis", "product_extraction", "ticket_triage"}
    for info in schemas.values():
        assert info["description"]
        assert info["json_schema"]["additionalProperties"] is False


# --- /providers -----------------------------------------------------------------------------


async def test_list_providers(make_client: Callable[..., httpx.AsyncClient]) -> None:
    async with make_client(ALLOWED_MODELS='{"bedrock": ["claude-*"]}') as c:
        r = await c.get("/api/v1/providers")
    body = r.json()
    assert body["default_provider"] == "openai"
    assert body["embedding_provider"] is None
    by_name = {p["name"]: p for p in body["providers"]}
    assert by_name["openai"]["is_default"] is True
    assert by_name["bedrock"]["allowed_models"] == ["claude-*"]
    assert "structured_output" not in by_name["bedrock"]["capabilities"]


async def test_capability_matrix(make_client: Callable[..., httpx.AsyncClient]) -> None:
    async with make_client(ALLOWED_MODELS='{"bedrock": ["claude-*"]}') as c:
        matrix = (await c.get("/api/v1/providers/capabilities")).json()
        lite = await c.get(
            "/api/v1/providers/capabilities", params={"provider": "bedrock", "model": "claude-lite"}
        )
        denied = await c.get(
            "/api/v1/providers/capabilities", params={"provider": "bedrock", "model": "other"}
        )
        no_provider = await c.get("/api/v1/providers/capabilities", params={"model": "x"})
    assert set(matrix["capabilities"]) == {c.value for c in Capability}
    rows = {row["provider"]: row for row in matrix["providers"]}
    assert rows["bedrock"]["capabilities"]["structured_output"] is False
    assert rows["bedrock"]["capabilities"]["image_input"] is True
    [row] = lite.json()["providers"]
    assert row["model"] == "claude-lite"
    assert row["capabilities"]["image_input"] is False  # per-model override
    assert denied.status_code == 400
    assert no_provider.status_code == 400


async def test_azure_deployments(make_client: Callable[..., httpx.AsyncClient]) -> None:
    async with make_client() as c:
        missing = await c.get("/api/v1/providers/azure/deployments")
    assert missing.status_code == 404
    assert "AZURE_AI_PROJECT_ENDPOINT" in missing.json()["error"]["message"]

    async with make_client(foundry=FakeFoundry()) as c:
        r = await c.get("/api/v1/providers/azure/deployments")
    assert r.status_code == 200
    assert r.json() == [
        {
            "name": "gpt",
            "model_name": "gpt-4.1",
            "model_version": "2025-04-14",
            "model_publisher": "OpenAI",
            "sku": "Standard",
            "capabilities": {},
        }
    ]


async def test_openapi_documents_the_api(client: httpx.AsyncClient) -> None:
    paths = (await client.get("/openapi.json")).json()["paths"]
    for path in (
        "/api/v1/ai/generate",
        "/api/v1/ai/stream",
        "/api/v1/ai/structured",
        "/api/v1/ai/schemas",
        "/api/v1/providers",
        "/api/v1/providers/capabilities",
    ):
        assert path in paths
