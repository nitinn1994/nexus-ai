"""Vertex-specific behaviour: wire format, ids and thought signatures, finish reasons, streams,
errors, embeddings.

Requests are serialized and responses parsed by google-genai itself
(tests/fakes/vertex_server.py); only the HTTP exchange is faked.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from pydantic import BaseModel

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    CapabilityNotSupportedError,
    ContentRefusedError,
    ModelOutputError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.capabilities import CapabilityResolver
from app.providers.registry import ProviderRegistry
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    ImagePart,
    Message,
    NamedToolChoice,
    Role,
    StreamEnd,
    TextDelta,
    TextPart,
    ToolCallEvent,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
)
from app.providers.vertex.errors import translate_vertex_error
from app.providers.vertex.mapping import SYNTHETIC_ID_PREFIX, THOUGHT_SIGNATURE_KEY
from app.providers.vertex.provider import (
    BASELINE_CAPABILITIES,
    VertexChatProvider,
    VertexEmbeddingProvider,
)
from tests.contract.harness import fast_retry
from tests.fakes import vertex_server as vx

MODEL = "gemini-test"
TOOL = ToolSpec(name="lookup", description="Look up", parameters={"type": "object"})
PNG = base64.b64encode(b"\x89PNG fake").decode()
SIGNATURE = base64.b64encode(b"opaque-thought-signature").decode()
BASE = "/v1beta1/projects/test-project/locations/us-central1/publishers/google/models"


@pytest.fixture
def server() -> vx.FakeVertex:
    return vx.FakeVertex()


def make_provider(server: vx.FakeVertex, *, max_attempts: int = 1) -> VertexChatProvider:
    return VertexChatProvider(
        server.client(),
        default_model=MODEL,
        capabilities=CapabilityResolver(ProviderName.VERTEX, BASELINE_CAPABILITIES, {}),
        retry=fast_retry(max_attempts),
    )


def ask(*messages: Message, **kw: Any) -> GenerationRequest:
    return GenerationRequest(messages=list(messages) or [Message.user("Hi")], **kw)


def generation_config(body: dict[str, Any]) -> dict[str, Any]:
    config: dict[str, Any] = body.get("generationConfig", {})
    return config


# --- request mapping ------------------------------------------------------------------------


async def test_request_wire_format(server: vx.FakeVertex) -> None:
    server.add_json(vx.response([{"text": "ok"}]))
    history = [
        Message.system("Be brief."),
        Message(
            role=Role.USER,
            parts=[
                TextPart(text="What is this?"),
                ImagePart(data_base64=PNG, media_type="image/png"),
            ],
        ),
        Message(
            role=Role.ASSISTANT,
            parts=[
                TextPart(text="Checking."),
                ToolCallPart(id="c1", name="lookup", arguments={"q": 1}),
                ToolCallPart(id="c2", name="lookup", arguments={"q": 2}),
            ],
        ),
        Message(
            role=Role.TOOL,
            parts=[ToolResultPart(tool_call_id="c1", name="lookup", content="found")],
        ),
        Message(
            role=Role.TOOL,
            parts=[ToolResultPart(tool_call_id="c2", name="lookup", content="boom", is_error=True)],
        ),
    ]
    await make_provider(server).generate(
        GenerationRequest(
            messages=history,
            tools=[TOOL],
            tool_choice="auto",
            temperature=0.3,
            max_output_tokens=64,
        )
    )
    path, body = server.requests[-1]
    assert path == f"{BASE}/{MODEL}:generateContent"
    assert body["systemInstruction"]["parts"] == [{"text": "Be brief."}]
    assert body["contents"] == [
        {
            "role": "user",
            "parts": [
                {"text": "What is this?"},
                {"inlineData": {"data": PNG, "mime_type": "image/png"}},
            ],
        },
        {
            "role": "model",
            "parts": [
                {"text": "Checking."},
                {"functionCall": {"id": "c1", "name": "lookup", "args": {"q": 1}}},
                {"functionCall": {"id": "c2", "name": "lookup", "args": {"q": 2}}},
            ],
        },
        # Responses to parallel calls are merged into one user turn; errors use the "error" key.
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "c1",
                        "name": "lookup",
                        "response": {"output": "found"},
                    }
                },
                {"functionResponse": {"id": "c2", "name": "lookup", "response": {"error": "boom"}}},
            ],
        },
    ]
    assert generation_config(body) == {"temperature": 0.3, "maxOutputTokens": 64}
    [tool] = body["tools"][0]["functionDeclarations"]
    assert tool["name"] == "lookup"
    assert tool["parameters_json_schema"] == {"type": "object"}
    assert body["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ("required", {"mode": "ANY"}),
        ("none", {"mode": "NONE"}),
        (NamedToolChoice(name="lookup"), {"mode": "ANY", "allowed_function_names": ["lookup"]}),
    ],
)
async def test_tool_choice_mapping(
    server: vx.FakeVertex, choice: Any, expected: dict[str, Any]
) -> None:
    server.add_json(vx.response([{"text": "ok"}]))
    await make_provider(server).generate(ask(tools=[TOOL], tool_choice=choice))
    assert server.bodies[-1]["toolConfig"]["functionCallingConfig"] == expected


async def test_http_image_url_is_rejected(server: vx.FakeVertex) -> None:
    msg = Message(role=Role.USER, parts=[ImagePart(url="https://example.com/cat.png")])
    with pytest.raises(CapabilityNotSupportedError, match="gs://"):
        await make_provider(server).generate(ask(msg))
    assert server.requests == []


async def test_gcs_image_is_sent_as_file_data(server: vx.FakeVertex) -> None:
    server.add_json(vx.response([{"text": "ok"}]))
    msg = Message(role=Role.USER, parts=[ImagePart(url="gs://bucket/cat.jpg")])
    await make_provider(server).generate(ask(msg))
    part = server.bodies[-1]["contents"][0]["parts"][0]
    # The SDK serializes nested fields in snake_case (as for inlineData); Vertex accepts both.
    assert part == {"fileData": {"file_uri": "gs://bucket/cat.jpg", "mime_type": "image/jpeg"}}


# --- ids and thought signatures -------------------------------------------------------------


async def test_missing_call_ids_are_synthesized_and_not_sent_back(server: vx.FakeVertex) -> None:
    provider = make_provider(server)
    server.add_json(vx.response([vx.function_call("lookup", {"q": 1})]))
    first = await provider.generate(ask(tools=[TOOL]))
    [call] = first.tool_calls
    assert call.id.startswith(SYNTHETIC_ID_PREFIX)

    server.add_json(vx.response([{"text": "done"}]))
    history = [
        Message.user("Hi"),
        first.message,
        Message(
            role=Role.TOOL,
            parts=[ToolResultPart(tool_call_id=call.id, name="lookup", content="x")],
        ),
    ]
    await provider.generate(GenerationRequest(messages=history, tools=[TOOL]))
    contents = server.bodies[-1]["contents"]
    assert "id" not in contents[1]["parts"][0]["functionCall"]
    assert "id" not in contents[2]["parts"][0]["functionResponse"]


async def test_thought_signature_round_trip(server: vx.FakeVertex) -> None:
    provider = make_provider(server)
    server.add_json(vx.response([vx.function_call("lookup", {}, "c1", signature=SIGNATURE)]))
    first = await provider.generate(ask(tools=[TOOL]))
    assert first.tool_calls[0].provider_data == {THOUGHT_SIGNATURE_KEY: SIGNATURE}
    # It survives JSON persistence of the conversation.
    restored = Message.model_validate_json(first.message.model_dump_json())

    server.add_json(vx.response([{"text": "done"}]))
    history = [
        Message.user("Hi"),
        restored,
        Message(
            role=Role.TOOL,
            parts=[ToolResultPart(tool_call_id="c1", name="lookup", content="x")],
        ),
    ]
    await provider.generate(GenerationRequest(messages=history, tools=[TOOL]))
    sent = server.bodies[-1]["contents"][1]["parts"][0]
    assert sent["thoughtSignature"] == SIGNATURE


# --- responses ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("finish", "expected"),
    [
        ("STOP", FinishReason.STOP),
        ("MAX_TOKENS", FinishReason.LENGTH),
        ("SAFETY", FinishReason.CONTENT_FILTER),
        ("RECITATION", FinishReason.CONTENT_FILTER),
        ("PROHIBITED_CONTENT", FinishReason.CONTENT_FILTER),
        ("OTHER", FinishReason.OTHER),
    ],
)
async def test_finish_reasons(server: vx.FakeVertex, finish: str, expected: FinishReason) -> None:
    server.add_json(vx.response([{"text": "x"}], finish))
    result = await make_provider(server).generate(ask())
    assert result.finish_reason is expected


@pytest.mark.parametrize("finish", ["MALFORMED_FUNCTION_CALL", "MISSING_THOUGHT_SIGNATURE"])
async def test_malformed_output_is_a_model_output_error(server: vx.FakeVertex, finish: str) -> None:
    server.add_json(vx.response([], finish))
    with pytest.raises(ModelOutputError, match=finish) as exc:
        await make_provider(server).generate(ask())
    assert exc.value.provider == "vertex"


async def test_blocked_prompt_returns_content_filter(server: vx.FakeVertex) -> None:
    server.add_json({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": vx.usage()})
    result = await make_provider(server).generate(ask())
    assert result.finish_reason is FinishReason.CONTENT_FILTER
    assert result.text == ""


async def test_no_candidates_without_block_reason_is_an_error(server: vx.FakeVertex) -> None:
    server.add_json({"usageMetadata": vx.usage()})
    with pytest.raises(ProviderError, match="no candidates"):
        await make_provider(server).generate(ask())


async def test_thoughts_are_dropped_and_counted_as_output(server: vx.FakeVertex) -> None:
    server.add_json(
        vx.response(
            [{"text": "thinking...", "thought": True}, {"text": "Answer"}],
            usage_=vx.usage(10, 4, thoughtsTokenCount=20, cachedContentTokenCount=6),
        )
    )
    result = await make_provider(server).generate(ask())
    assert result.text == "Answer"
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (10, 24)
    assert result.usage.total_tokens == 34
    assert result.usage.cached_input_tokens == 6
    assert result.model == "gemini-test-001"  # modelVersion from the response
    assert result.response_id == "resp-1"


class City(BaseModel):
    name: str


async def test_structured_output_sends_json_schema(server: vx.FakeVertex) -> None:
    server.add_json(vx.response([{"text": '{"name": "Pune"}'}]))
    out = await make_provider(server).generate_structured(ask(), City)
    assert out.output == City(name="Pune")
    config = generation_config(server.bodies[-1])
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == City.model_json_schema()


async def test_structured_output_safety_block(server: vx.FakeVertex) -> None:
    server.add_json(vx.response([], "SAFETY"))
    with pytest.raises(ContentRefusedError):
        await make_provider(server).generate_structured(ask(), City)


async def test_structured_output_invalid_json(server: vx.FakeVertex) -> None:
    server.add_json(vx.response([{"text": "not json"}]))
    with pytest.raises(ModelOutputError):
        await make_provider(server).generate_structured(ask(), City)


# --- streaming ------------------------------------------------------------------------------


async def test_stream_uses_sse_endpoint_and_reports_usage(server: vx.FakeVertex) -> None:
    server.add_stream(vx.text_chunks(["a", "b", "c"], finish="MAX_TOKENS"))
    events = [e async for e in make_provider(server).stream(ask())]
    assert server.requests[-1][0] == f"{BASE}/{MODEL}:streamGenerateContent"
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["a", "b", "c"]
    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.finish_reason is FinishReason.LENGTH
    assert end.usage is not None and end.usage.output_tokens == 3  # last chunk wins


async def test_stream_tool_call_keeps_signature(server: vx.FakeVertex) -> None:
    server.add_stream([vx.response([vx.function_call("lookup", {"q": 1}, signature=SIGNATURE)])])
    events = [e async for e in make_provider(server).stream(ask(tools=[TOOL]))]
    [call] = [e.call for e in events if isinstance(e, ToolCallEvent)]
    assert call.provider_data == {THOUGHT_SIGNATURE_KEY: SIGNATURE}
    assert call.id.startswith(SYNTHETIC_ID_PREFIX)


async def test_stream_blocked_prompt(server: vx.FakeVertex) -> None:
    server.add_stream([{"promptFeedback": {"blockReason": "SAFETY"}}])
    events = [e async for e in make_provider(server).stream(ask())]
    assert isinstance(events[-1], StreamEnd)
    assert events[-1].finish_reason is FinishReason.CONTENT_FILTER


async def test_truncated_stream_is_an_error(server: vx.FakeVertex) -> None:
    server.add_stream([vx.response([{"text": "par"}], finish=None)])
    with pytest.raises(ProviderError, match="ended before"):
        [e async for e in make_provider(server).stream(ask())]


async def test_stream_open_is_retried_on_rate_limit(server: vx.FakeVertex) -> None:
    server.add_error(429, "RESOURCE_EXHAUSTED")
    server.add_stream(vx.text_chunks(["ok"]))
    events = [e async for e in make_provider(server, max_attempts=2).stream(ask())]
    assert isinstance(events[-1], StreamEnd)
    assert len(server.requests) == 2


# --- error mapping --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "status", "error_type", "attempts"),
    [
        (400, "INVALID_ARGUMENT", ProviderBadRequestError, 1),
        (401, "UNAUTHENTICATED", ProviderAuthError, 1),
        (404, "NOT_FOUND", ProviderError, 1),
        (429, "RESOURCE_EXHAUSTED", ProviderRateLimitError, 3),
        (500, "INTERNAL", ProviderUnavailableError, 3),
        (503, "UNAVAILABLE", ProviderUnavailableError, 3),
        (504, "DEADLINE_EXCEEDED", ProviderTimeoutError, 3),
    ],
)
async def test_api_errors(
    server: vx.FakeVertex, code: int, status: str, error_type: type[Exception], attempts: int
) -> None:
    for _ in range(attempts):
        server.add_error(code, status, "Model gemini-x does not support function calling")
    with pytest.raises(error_type) as exc:
        await make_provider(server, max_attempts=3).generate(ask())
    assert type(exc.value) is error_type
    assert len(server.requests) == attempts


async def test_bad_request_message_is_passed_through(server: vx.FakeVertex) -> None:
    server.add_error(400, "INVALID_ARGUMENT", "Function calling is not enabled for this model")
    with pytest.raises(ProviderBadRequestError, match="Function calling is not enabled"):
        await make_provider(server).generate(ask())


async def test_permission_denied_does_not_echo_principal(server: vx.FakeVertex) -> None:
    server.add_error(403, "PERMISSION_DENIED", "Denied for sa@proj.iam.gserviceaccount.com")
    with pytest.raises(ProviderAuthError) as exc:
        await make_provider(server).generate(ask())
    assert "gserviceaccount" not in exc.value.message


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (DefaultCredentialsError("no ADC"), ProviderAuthError),  # type: ignore[no-untyped-call]
        (RefreshError("expired"), ProviderAuthError),  # type: ignore[no-untyped-call]
        (httpx2.ReadTimeout("slow"), ProviderTimeoutError),
        (httpx2.ConnectError("down"), ProviderUnavailableError),
        (ValueError("not ours"), type(None)),
    ],
)
def test_sdk_and_auth_exceptions(exc: Exception, expected: type[object]) -> None:
    assert type(translate_vertex_error(exc)) is expected


# --- embeddings -----------------------------------------------------------------------------


def embed_response(*vectors: list[float]) -> dict[str, Any]:
    return {
        "predictions": [
            {"embeddings": {"values": v, "statistics": {"token_count": 2, "truncated": False}}}
            for v in vectors
        ]
    }


async def test_embeddings_task_type_and_tokens(server: vx.FakeVertex) -> None:
    server.add_json(embed_response([0.1, 0.2], [0.3, 0.4]))
    provider = VertexEmbeddingProvider(
        server.client(), model="text-embedding-005", retry=fast_retry(1)
    )
    result = await provider.embed(["a", "b"], input_type="query")
    path, body = server.requests[-1]
    assert path == f"{BASE}/text-embedding-005:predict"
    assert body["instances"] == [
        {"content": "a", "task_type": "RETRIEVAL_QUERY"},
        {"content": "b", "task_type": "RETRIEVAL_QUERY"},
    ]
    assert result.vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert result.usage is not None and result.usage.input_tokens == 4

    server.add_json(embed_response([0.5]))
    await provider.embed(["doc"])
    assert server.bodies[-1]["instances"][0]["task_type"] == "RETRIEVAL_DOCUMENT"


async def test_embeddings_batching(server: vx.FakeVertex) -> None:
    provider = VertexEmbeddingProvider(
        server.client(), model="text-embedding-005", retry=fast_retry(1)
    )
    texts = [f"t{i}" for i in range(provider.max_batch_size + 1)]
    server.add_json(embed_response(*[[float(i)] for i in range(provider.max_batch_size)]))
    server.add_json(embed_response([99.0]))
    result = await provider.embed(texts)
    assert len(server.requests) == 2
    assert result.vectors[-1] == [99.0]


def test_maas_embedding_models_embed_one_text_per_request(server: vx.FakeVertex) -> None:
    provider = VertexEmbeddingProvider(
        server.client(), model="some-embedding-maas", retry=fast_retry(1)
    )
    assert provider.max_batch_size == 1


# --- wiring ---------------------------------------------------------------------------------


async def test_registry_builds_vertex_without_credentials(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(
        AI_PROVIDER="vertex",
        GOOGLE_CLOUD_PROJECT="my-project",
        GOOGLE_CLOUD_LOCATION="europe-west4",
        VERTEX_MODEL="gemini-x",
        EMBEDDING_PROVIDER="vertex",
        VERTEX_EMBEDDING_MODEL="text-embedding-005",
        REQUEST_TIMEOUT_SECONDS="12.5",
    )
    registry = ProviderRegistry.from_settings(settings)
    chat = registry.chat()
    assert isinstance(chat, VertexChatProvider)
    assert chat.default_model == "gemini-x"
    api = chat._client._api_client
    assert (api.vertexai, api.project, api.location) == (True, "my-project", "europe-west4")
    assert api._http_options.timeout == 12500
    assert api._http_options.retry_options is None  # the SDK never retries
    # aiohttp is installed (azure-core[aio]); Vertex must still use httpx2.
    assert api._use_aiohttp() is False
    assert registry.embedding().model == "text-embedding-005"
    await registry.aclose()
