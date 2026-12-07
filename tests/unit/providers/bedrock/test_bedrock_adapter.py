"""Bedrock-specific behaviour: Converse wire format, stop reasons, streams, errors, embeddings.

Requests go through botocore's real serializer and responses through its real parser
(tests/fakes/bedrock_server.py); only the HTTP exchange is faked.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any

import pytest
from botocore.exceptions import EndpointConnectionError, NoCredentialsError, ReadTimeoutError
from pydantic import BaseModel

from app.core.config import ProviderName, Settings
from app.core.exceptions import (
    CapabilityNotSupportedError,
    ConfigurationError,
    ContentRefusedError,
    InvalidRequestError,
    ModelOutputError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.bedrock.errors import translate_bedrock_error
from app.providers.bedrock.provider import (
    BASELINE_CAPABILITIES,
    BedrockChatProvider,
    BedrockEmbeddingProvider,
    iterate_in_thread,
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
from tests.contract.harness import fast_retry
from tests.fakes import bedrock_server as br

MODEL = "anthropic.test-v1:0"
TOOL = ToolSpec(name="lookup", description="Look up", parameters={"type": "object"})
PNG = base64.b64encode(b"\x89PNG fake").decode()


@pytest.fixture
def server() -> br.FakeBedrock:
    return br.FakeBedrock()


def make_provider(
    server: br.FakeBedrock, *, max_attempts: int = 1, guardrail: tuple[str, str] | None = None
) -> BedrockChatProvider:
    return BedrockChatProvider(
        server.client(),
        default_model=MODEL,
        capabilities=CapabilityResolver(ProviderName.BEDROCK, BASELINE_CAPABILITIES, {}),
        retry=fast_retry(max_attempts),
        guardrail=guardrail,
    )


def ask(*messages: Message, **kw: Any) -> GenerationRequest:
    return GenerationRequest(messages=list(messages) or [Message.user("Hi")], **kw)


# --- request mapping ------------------------------------------------------------------------


async def test_request_wire_format(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": "ok"}]))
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
                ToolCallPart(id="t1", name="lookup", arguments={"q": 1}),
            ],
        ),
        Message(
            role=Role.TOOL,
            parts=[
                ToolResultPart(tool_call_id="t1", name="lookup", content="found", is_error=False)
            ],
        ),
        Message.user("Thanks, and?"),
    ]
    await make_provider(server, guardrail=("gr-1", "3")).generate(
        GenerationRequest(
            messages=history,
            tools=[TOOL],
            tool_choice="auto",
            temperature=0.2,
            max_output_tokens=50,
        )
    )
    path, body = server.requests[-1]
    assert path == "/model/anthropic.test-v1%3A0/converse"
    assert body["system"] == [{"text": "Be brief."}]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"text": "What is this?"},
                {"image": {"format": "png", "source": {"bytes": PNG}}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"text": "Checking."},
                {"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"q": 1}}},
            ],
        },
        # The tool result and the following user text are merged into one user turn.
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "t1", "content": [{"text": "found"}]}},
                {"text": "Thanks, and?"},
            ],
        },
    ]
    assert body["inferenceConfig"] == {"maxTokens": 50, "temperature": 0.2}
    assert body["toolConfig"] == {
        "tools": [
            {
                "toolSpec": {
                    "name": "lookup",
                    "description": "Look up",
                    "inputSchema": {"json": {"type": "object"}},
                }
            }
        ],
        "toolChoice": {"auto": {}},
    }
    assert body["guardrailConfig"] == {"guardrailIdentifier": "gr-1", "guardrailVersion": "3"}
    assert "outputConfig" not in body


@pytest.mark.parametrize(
    ("choice", "expected"),
    [("required", {"any": {}}), (NamedToolChoice(name="lookup"), {"tool": {"name": "lookup"}})],
)
async def test_tool_choice_mapping(
    server: br.FakeBedrock, choice: Any, expected: dict[str, Any]
) -> None:
    server.add_json(br.converse([{"text": "ok"}]))
    await make_provider(server).generate(ask(tools=[TOOL], tool_choice=choice))
    assert server.bodies[-1]["toolConfig"]["toolChoice"] == expected


async def test_tool_history_without_tools_is_sent_as_text(server: br.FakeBedrock) -> None:
    """Converse rejects toolUse/toolResult blocks without a toolConfig (ValidationException),
    so a later turn that declares no tools sends the earlier exchange as text."""
    server.add_json(br.converse([{"text": "ok"}]))
    history = [
        Message.user("Stock?"),
        Message(
            role=Role.ASSISTANT,
            parts=[
                TextPart(text="Checking."),
                ToolCallPart(id="t1", name="lookup", arguments={"sku": "A"}),
            ],
        ),
        Message(
            role=Role.TOOL,
            parts=[ToolResultPart(tool_call_id="t1", name="lookup", content='{"qty": 3}')],
        ),
        Message.assistant("3 left."),
        Message.user("Thanks"),
    ]
    await make_provider(server).generate(ask(*history))
    body = server.bodies[-1]
    assert "toolConfig" not in body
    assert body["messages"] == [
        {"role": "user", "content": [{"text": "Stock?"}]},
        {
            "role": "assistant",
            "content": [
                {"text": "Checking."},
                {"text": '[Called tool lookup (id t1) with {"sku": "A"}]'},
            ],
        },
        {"role": "user", "content": [{"text": '[Tool lookup (id t1) result: {"qty": 3}]'}]},
        {"role": "assistant", "content": [{"text": "3 left."}]},
        {"role": "user", "content": [{"text": "Thanks"}]},
    ]
    # With tools declared, the same history uses native blocks.
    server.add_json(br.converse([{"text": "ok"}]))
    await make_provider(server).generate(ask(*history, tools=[TOOL]))
    blocks = [b for m in server.bodies[-1]["messages"] for b in m["content"]]
    assert any("toolUse" in b for b in blocks) and any("toolResult" in b for b in blocks)


async def test_tool_choice_none_is_rejected_not_dropped(server: br.FakeBedrock) -> None:
    with pytest.raises(CapabilityNotSupportedError, match="tool_choice 'none'"):
        await make_provider(server).generate(ask(tools=[TOOL], tool_choice="none"))
    assert server.requests == []


async def test_http_image_url_is_rejected(server: br.FakeBedrock) -> None:
    msg = Message(role=Role.USER, parts=[ImagePart(url="https://example.com/cat.png")])
    with pytest.raises(CapabilityNotSupportedError, match="image URLs"):
        await make_provider(server).generate(ask(msg))
    assert server.requests == []


async def test_s3_image_uri_is_sent_as_s3_location(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": "ok"}]))
    msg = Message(role=Role.USER, parts=[ImagePart(url="s3://bucket/cat.JPG")])
    await make_provider(server).generate(ask(msg))
    image = server.bodies[-1]["messages"][0]["content"][0]["image"]
    assert image == {"format": "jpeg", "source": {"s3Location": {"uri": "s3://bucket/cat.JPG"}}}


async def test_s3_image_with_unknown_extension_is_rejected(server: br.FakeBedrock) -> None:
    msg = Message(role=Role.USER, parts=[ImagePart(url="s3://bucket/cat")])
    with pytest.raises(InvalidRequestError):
        await make_provider(server).generate(ask(msg))


# --- responses ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", FinishReason.STOP),
        ("stop_sequence", FinishReason.STOP),
        ("max_tokens", FinishReason.LENGTH),
        ("model_context_window_exceeded", FinishReason.LENGTH),
        ("guardrail_intervened", FinishReason.CONTENT_FILTER),
        ("content_filtered", FinishReason.CONTENT_FILTER),
    ],
)
async def test_stop_reasons(
    server: br.FakeBedrock, stop_reason: str, expected: FinishReason
) -> None:
    server.add_json(br.converse([{"text": "x"}], stop_reason))
    result = await make_provider(server).generate(ask())
    assert result.finish_reason is expected


async def test_malformed_tool_use_is_a_model_output_error(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": ""}], "malformed_tool_use"))
    with pytest.raises(ModelOutputError) as exc:
        await make_provider(server).generate(ask())
    assert exc.value.provider == "bedrock"


async def test_usage_model_and_request_id(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": "x"}], usage_=br.usage(10, 2, cacheReadInputTokens=8)))
    result = await make_provider(server).generate(ask())
    assert result.usage is not None
    assert result.usage.cached_input_tokens == 8
    assert result.model == MODEL
    # Reasoning and other non-neutral blocks are dropped; empty output still yields a message.
    server.add_json(br.converse([{"reasoningContent": {"reasoningText": {"text": "hmm"}}}]))
    empty = await make_provider(server).generate(ask())
    assert empty.text == ""


class City(BaseModel):
    name: str


async def test_structured_output_sends_output_config(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": '{"name": "Pune"}'}]))
    out = await make_provider(server).generate_structured(ask(), City)
    assert out.output == City(name="Pune")
    fmt = server.bodies[-1]["outputConfig"]["textFormat"]
    assert fmt["type"] == "json_schema"
    assert fmt["structure"]["jsonSchema"]["name"] == "City"
    assert json.loads(fmt["structure"]["jsonSchema"]["schema"]) == City.model_json_schema()


async def test_structured_output_blocked_by_guardrail(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": "Sorry, blocked."}], "guardrail_intervened"))
    with pytest.raises(ContentRefusedError):
        await make_provider(server).generate_structured(ask(), City)


async def test_structured_output_invalid_json(server: br.FakeBedrock) -> None:
    server.add_json(br.converse([{"text": '{"nom": 1}'}]))
    with pytest.raises(ModelOutputError):
        await make_provider(server).generate_structured(ask(), City)


# --- streaming ------------------------------------------------------------------------------


async def test_stream_sends_to_converse_stream_and_reports_usage(server: br.FakeBedrock) -> None:
    server.add_events(br.text_stream(["a", "b"], stop_reason="max_tokens"))
    events = [e async for e in make_provider(server).stream(ask())]
    assert server.requests[-1][0].endswith("/converse-stream")
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["a", "b"]
    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.finish_reason is FinishReason.LENGTH
    assert end.usage is not None and end.usage.total_tokens == 12


async def test_stream_tool_call_with_invalid_json_keeps_raw_arguments(
    server: br.FakeBedrock,
) -> None:
    server.add_events(br.tool_stream("t9", "lookup", ['{"q": ', "oops"]))
    events = [e async for e in make_provider(server).stream(ask(tools=[TOOL]))]
    [call] = [e.call for e in events if isinstance(e, ToolCallEvent)]
    assert call.raw_arguments == '{"q": oops'
    assert call.arguments == {}


async def test_mid_stream_throttling_is_translated_and_not_retried(
    server: br.FakeBedrock,
) -> None:
    server.add_events(
        [
            br.event("messageStart", {"role": "assistant"}),
            br.event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hel"}}),
            br.stream_exception("throttlingException", "Too many tokens"),
        ]
    )
    received: list[str] = []
    with pytest.raises(ProviderRateLimitError) as exc:
        async for e in make_provider(server, max_attempts=3).stream(ask()):
            if isinstance(e, TextDelta):
                received.append(e.text)
    assert received == ["Hel"]
    assert exc.value.provider == "bedrock"
    assert len(server.requests) == 1


async def test_stream_open_is_retried_on_throttling(server: br.FakeBedrock) -> None:
    server.add_error(429, "ThrottlingException")
    server.add_events(br.text_stream(["ok"]))
    events = [e async for e in make_provider(server, max_attempts=2).stream(ask())]
    assert isinstance(events[-1], StreamEnd)
    assert len(server.requests) == 2


async def test_truncated_stream_is_an_error(server: br.FakeBedrock) -> None:
    server.add_events(
        [br.event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "x"}})]
    )
    with pytest.raises(ProviderError, match="ended before"):
        [e async for e in make_provider(server).stream(ask())]


async def test_iterate_in_thread_preserves_order() -> None:
    assert [x async for x in iterate_in_thread(iter(range(5)))] == [0, 1, 2, 3, 4]


# --- error mapping --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "error_type", "attempts"),
    [
        (400, "ValidationException", ProviderBadRequestError, 1),
        (400, "ServiceQuotaExceededException", ProviderQuotaExceededError, 1),
        (404, "ResourceNotFoundException", ProviderError, 1),
        (424, "ModelErrorException", ProviderError, 1),
        (408, "ModelTimeoutException", ProviderTimeoutError, 3),
        (429, "ModelNotReadyException", ProviderUnavailableError, 3),
        (500, "InternalServerException", ProviderUnavailableError, 3),
        (503, "ServiceUnavailableException", ProviderUnavailableError, 3),
    ],
)
async def test_service_errors(
    server: br.FakeBedrock, status: int, code: str, error_type: type[Exception], attempts: int
) -> None:
    for _ in range(attempts):
        server.add_error(status, code, "The model does not support tool use")
    with pytest.raises(error_type) as exc:
        await make_provider(server, max_attempts=3).generate(ask())
    assert type(exc.value) is error_type
    assert len(server.requests) == attempts


async def test_validation_message_is_passed_through(server: br.FakeBedrock) -> None:
    server.add_error(400, "ValidationException", "This model doesn't support tool use.")
    with pytest.raises(ProviderBadRequestError, match="doesn't support tool use"):
        await make_provider(server).generate(ask())


async def test_access_denied_does_not_echo_principal(server: br.FakeBedrock) -> None:
    server.add_error(403, "AccessDeniedException", "User: arn:aws:iam::123456789012:user/bob")
    with pytest.raises(ProviderAuthError) as exc:
        await make_provider(server).generate(ask())
    assert "arn:aws" not in exc.value.message
    assert "model access" in exc.value.message


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (NoCredentialsError(), ProviderAuthError),
        (ReadTimeoutError(endpoint_url="https://x"), ProviderTimeoutError),
        (EndpointConnectionError(endpoint_url="https://x"), ProviderUnavailableError),
        (ValueError("not ours"), type(None)),
    ],
)
def test_botocore_exceptions(exc: Exception, expected: type[object]) -> None:
    assert type(translate_bedrock_error(exc)) is expected


# --- embeddings -----------------------------------------------------------------------------


def embedder(server: br.FakeBedrock, model: str) -> BedrockEmbeddingProvider:
    return BedrockEmbeddingProvider(server.client(), model=model, retry=fast_retry(1))


async def test_titan_embeddings_one_request_per_text(server: br.FakeBedrock) -> None:
    server.add_json({"embedding": [0.1, 0.2], "inputTextTokenCount": 3})
    server.add_json({"embedding": [0.3, 0.4], "inputTextTokenCount": 4})
    result = await embedder(server, "amazon.titan-embed-text-v2:0").embed(["one", "two"])
    # Requests run concurrently; compare as sets of (input, vector) via request order.
    sent = [b["inputText"] for b in server.bodies]
    assert sorted(sent) == ["one", "two"]
    assert len(result.vectors) == 2
    assert result.usage is not None and result.usage.input_tokens == 7
    assert all(p.endswith("/invoke") for p, _ in server.requests)


async def test_cohere_embeddings_batch_and_input_type(server: br.FakeBedrock) -> None:
    server.add_json(
        {"embeddings": {"float": [[1.0], [2.0]]}, "response_type": "embeddings_by_type"}
    )
    result = await embedder(server, "cohere.embed-english-v3").embed(["a", "b"], input_type="query")
    assert server.bodies == [
        {"texts": ["a", "b"], "input_type": "search_query", "embedding_types": ["float"]}
    ]
    assert result.vectors == [[1.0], [2.0]]


async def test_cohere_plain_list_response(server: br.FakeBedrock) -> None:
    server.add_json({"embeddings": [[1.0]], "response_type": "embeddings_floats"})
    result = await embedder(server, "us.cohere.embed-multilingual-v3").embed(["a"])
    assert server.bodies[-1]["input_type"] == "search_document"
    assert result.vectors == [[1.0]]


async def test_embedding_throttling_is_retried(server: br.FakeBedrock) -> None:
    server.add_error(429, "ThrottlingException")
    server.add_json({"embedding": [0.5], "inputTextTokenCount": 1})
    provider = BedrockEmbeddingProvider(
        server.client(), model="amazon.titan-embed-text-v2:0", retry=fast_retry(2)
    )
    result = await provider.embed(["x"])
    assert result.vectors == [[0.5]]


def test_unknown_embedding_model_fails_at_construction(server: br.FakeBedrock) -> None:
    with pytest.raises(ConfigurationError, match="Unsupported Bedrock embedding model"):
        embedder(server, "acme.embed-1")


# --- wiring ---------------------------------------------------------------------------------


async def test_registry_builds_bedrock_without_credentials(
    make_settings: Callable[..., Settings],
) -> None:
    settings = make_settings(
        AI_PROVIDER="bedrock",
        AWS_REGION="eu-west-1",
        AWS_BEDROCK_MODEL_ID="some.model-v1:0",
        EMBEDDING_PROVIDER="bedrock",
        AWS_BEDROCK_EMBEDDING_MODEL_ID="amazon.titan-embed-text-v2:0",
        AWS_BEDROCK_GUARDRAIL_ID="gr",
        AWS_BEDROCK_GUARDRAIL_VERSION="1",
    )
    registry = ProviderRegistry.from_settings(settings)
    chat = registry.chat()
    assert isinstance(chat, BedrockChatProvider)
    assert chat.default_model == "some.model-v1:0"
    assert chat._guardrail == ("gr", "1")
    assert chat._client.meta.region_name == "eu-west-1"
    assert registry.embedding().model == "amazon.titan-embed-text-v2:0"
    await registry.aclose()
