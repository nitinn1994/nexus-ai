"""OpenAI-specific behaviour: wire format, edge cases, error mapping, embeddings."""

from __future__ import annotations

import json

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.core.config import ProviderName
from app.core.exceptions import (
    ContentRefusedError,
    ModelOutputError,
    ProviderBadRequestError,
    ProviderError,
    ProviderQuotaExceededError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.capabilities import CapabilityResolver
from app.providers.openai.errors import translate_openai_error
from app.providers.openai.provider import (
    BASELINE_CAPABILITIES,
    OpenAIChatProvider,
    OpenAIEmbeddingProvider,
)
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    ImagePart,
    Message,
    NamedToolChoice,
    Role,
    StreamEnd,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
)
from tests.contract.harness import fast_retry
from tests.fakes import openai_server as oa

TOOL = ToolSpec(name="lookup", description="Look up", parameters={"type": "object"})


@pytest.fixture
def server() -> oa.FakeOpenAI:
    return oa.FakeOpenAI()


def client(server: oa.FakeOpenAI) -> AsyncOpenAI:
    return AsyncOpenAI(api_key="sk-test", max_retries=0, http_client=server.http_client())


@pytest.fixture
def provider(server: oa.FakeOpenAI) -> OpenAIChatProvider:
    return OpenAIChatProvider(
        client(server),
        default_model="gpt-default",
        capabilities=CapabilityResolver(ProviderName.OPENAI, BASELINE_CAPABILITIES, {}),
        retry=fast_retry(1),
    )


class Pet(BaseModel):
    name: str


# --- request construction -------------------------------------------------------------------


async def test_request_wire_format(server: oa.FakeOpenAI, provider: OpenAIChatProvider) -> None:
    server.add(oa.response_body([oa.text_item("ok")]))
    await provider.generate(
        GenerationRequest(
            model="gpt-override",
            messages=[
                Message.system("Be brief."),
                Message(
                    role=Role.USER,
                    parts=[
                        TextPart(text="What is this?"),
                        ImagePart(url="https://img/x.png"),
                        ImagePart(data_base64="aGk=", media_type="image/png"),
                    ],
                ),
                Message(
                    role=Role.ASSISTANT,
                    parts=[
                        TextPart(text="Checking."),
                        ToolCallPart(id="c1", name="lookup", arguments={"q": 1}),
                        ToolCallPart(id="c2", name="lookup", raw_arguments="{bad"),
                    ],
                ),
                Message(
                    role=Role.TOOL,
                    parts=[
                        ToolResultPart(tool_call_id="c1", name="lookup", content="r1"),
                        ToolResultPart(
                            tool_call_id="c2", name="lookup", content="r2", is_error=True
                        ),
                    ],
                ),
            ],
            tools=[TOOL],
            tool_choice=NamedToolChoice(name="lookup"),
            temperature=0.2,
            max_output_tokens=50,
        )
    )
    [request] = server.requests
    assert request.url.path == "/v1/responses"
    assert request.headers["authorization"] == "Bearer sk-test"
    body = server.bodies[0]
    assert body["model"] == "gpt-override"
    assert body["store"] is False
    assert body["temperature"] == 0.2
    assert body["max_output_tokens"] == 50
    assert body["tool_choice"] == {"type": "function", "name": "lookup"}
    assert body["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up",
            "parameters": {"type": "object"},
            "strict": False,
        }
    ]
    assert body["input"] == [
        {"type": "message", "role": "system", "content": "Be brief."},
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "What is this?"},
                {"type": "input_image", "image_url": "https://img/x.png", "detail": "auto"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aGk=",
                    "detail": "auto",
                },
            ],
        },
        {"type": "message", "role": "assistant", "content": "Checking."},
        {"type": "function_call", "call_id": "c1", "name": "lookup", "arguments": '{"q": 1}'},
        {"type": "function_call", "call_id": "c2", "name": "lookup", "arguments": "{bad"},
        {"type": "function_call_output", "call_id": "c1", "output": "r1"},
        {"type": "function_call_output", "call_id": "c2", "output": "r2"},
    ]


async def test_default_model_and_no_optional_params(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.response_body([oa.text_item("ok")]))
    await provider.generate(GenerationRequest(messages=[Message.user("hi")]))
    body = server.bodies[0]
    assert body["model"] == "gpt-default"
    for absent in ("tools", "tool_choice", "temperature", "max_output_tokens"):
        assert absent not in body


async def test_structured_sends_strict_json_schema(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.response_body([oa.text_item('{"name": "Rex"}')]))
    out = await provider.generate_structured(
        GenerationRequest(messages=[Message.user("name a dog")]), Pet
    )
    assert out.output == Pet(name="Rex")
    fmt = server.bodies[0]["text"]["format"]
    assert fmt["type"] == "json_schema"
    assert fmt["strict"] is True
    assert fmt["schema"]["additionalProperties"] is False


# --- response edge cases --------------------------------------------------------------------


async def test_cached_tokens_and_length_finish(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(
        oa.response_body(
            [oa.text_item("partial")],
            status="incomplete",
            incomplete_reason="max_output_tokens",
            usage_=oa.usage(100, 10, cached=64),
        )
    )
    result = await provider.generate(GenerationRequest(messages=[Message.user("x")]))
    assert result.finish_reason is FinishReason.LENGTH
    assert result.usage is not None
    assert result.usage.cached_input_tokens == 64
    assert result.response_id == "resp_123"


async def test_refusal_in_plain_generation_is_content_filter(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.response_body([oa.text_item("I can't help with that.", refusal=True)]))
    result = await provider.generate(GenerationRequest(messages=[Message.user("x")]))
    assert result.finish_reason is FinishReason.CONTENT_FILTER
    assert result.text == "I can't help with that."


async def test_refusal_in_structured_generation_raises(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.response_body([oa.text_item("No.", refusal=True)]))
    with pytest.raises(ContentRefusedError):
        await provider.generate_structured(GenerationRequest(messages=[Message.user("x")]), Pet)


async def test_invalid_structured_output_raises_model_output_error(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.response_body([oa.text_item('{"wrong": 1}')]))
    with pytest.raises(ModelOutputError):
        await provider.generate_structured(GenerationRequest(messages=[Message.user("x")]), Pet)


async def test_malformed_tool_arguments_preserved_as_raw(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.response_body([oa.call_item("c1", "lookup", '["not", "an", "object"]')]))
    result = await provider.generate(GenerationRequest(messages=[Message.user("x")], tools=[TOOL]))
    [call] = result.tool_calls
    assert call.arguments == {}
    assert call.raw_arguments == '["not", "an", "object"]'


async def test_failed_response_raises(server: oa.FakeOpenAI, provider: OpenAIChatProvider) -> None:
    body = oa.response_body([], status="failed")
    body["error"] = {"code": "server_error", "message": "model crashed"}
    server.add(body)
    with pytest.raises(ProviderError, match="model crashed") as exc:
        await provider.generate(GenerationRequest(messages=[Message.user("x")]))
    assert exc.value.provider == "openai"


async def test_stream_failure_event_raises(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.sse([{"type": "error", "code": "rate_limit_exceeded", "message": "slow"}]))
    with pytest.raises(ProviderRateLimitError) as exc:
        [e async for e in provider.stream(GenerationRequest(messages=[Message.user("x")]))]
    assert exc.value.provider == "openai"


async def test_truncated_stream_raises(server: oa.FakeOpenAI, provider: OpenAIChatProvider) -> None:
    server.add(
        oa.sse(
            [
                {
                    "type": "response.output_text.delta",
                    "item_id": "m",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "Hel",
                    "logprobs": [],
                }
            ]
        )
    )
    events = []
    with pytest.raises(ProviderError, match="ended before"):
        async for e in provider.stream(GenerationRequest(messages=[Message.user("x")])):
            events.append(e)
    assert not any(isinstance(e, StreamEnd) for e in events)


async def test_stream_request_sets_stream_flag(
    server: oa.FakeOpenAI, provider: OpenAIChatProvider
) -> None:
    server.add(oa.sse([{"type": "response.completed", "response": oa.response_body([])}]))
    [e async for e in provider.stream(GenerationRequest(messages=[Message.user("x")]))]
    assert server.bodies[0]["stream"] is True


# --- error mapping --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (oa.error(429, "insufficient_quota"), ProviderQuotaExceededError),
        (oa.error(429, "rate_limit_exceeded"), ProviderRateLimitError),
        (oa.error(400, "invalid_value", "bad temperature"), ProviderBadRequestError),
        (oa.error(404, "model_not_found"), ProviderError),
        (oa.error(500, "server_error"), ProviderUnavailableError),
        (oa.error(503, "overloaded"), ProviderUnavailableError),
    ],
)
async def test_http_errors_mapped(
    server: oa.FakeOpenAI,
    provider: OpenAIChatProvider,
    response: httpx2.Response,
    expected: type[ProviderError],
) -> None:
    server.add(response)
    with pytest.raises(expected) as exc:
        await provider.generate(GenerationRequest(messages=[Message.user("x")]))
    assert type(exc.value) is expected


async def test_quota_is_not_retried(server: oa.FakeOpenAI) -> None:
    provider = OpenAIChatProvider(
        client(server),
        default_model="m",
        capabilities=CapabilityResolver(ProviderName.OPENAI, BASELINE_CAPABILITIES, {}),
        retry=fast_retry(3),
    )
    server.add(oa.error(429, "insufficient_quota"))
    with pytest.raises(ProviderQuotaExceededError):
        await provider.generate(GenerationRequest(messages=[Message.user("x")]))
    assert len(server.requests) == 1


async def test_retry_after_header_parsed(server: oa.FakeOpenAI) -> None:
    server.add(oa.error(429, "rate_limit_exceeded", **{"retry-after": "12"}))
    import openai

    with pytest.raises(openai.RateLimitError) as raw:
        await client(server).responses.create(model="m", input="x")
    translated = translate_openai_error(raw.value)
    assert isinstance(translated, ProviderRateLimitError)
    assert translated.retry_after == 12.0


async def test_connection_and_timeout_errors_mapped() -> None:
    import openai

    def boom(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    def slow(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    for handler, expected in ((boom, ProviderUnavailableError), (slow, ProviderTimeoutError)):
        c = AsyncOpenAI(
            api_key="k",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        )
        with pytest.raises(openai.APIConnectionError) as raw:
            await c.responses.create(model="m", input="x")
        assert type(translate_openai_error(raw.value)) is expected


# --- embeddings -----------------------------------------------------------------------------


def embedding_body(vectors: list[list[float]], tokens: int) -> dict[str, object]:
    # Return out of order to prove the adapter sorts by index.
    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)][
        ::-1
    ]
    return {
        "object": "list",
        "data": data,
        "model": "emb",
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


async def test_embeddings_batched_ordered_and_counted(server: oa.FakeOpenAI) -> None:
    embedder = OpenAIEmbeddingProvider(
        client(server), model="emb", retry=fast_retry(1), dimensions=2
    )
    embedder.max_batch_size = 2
    server.add(embedding_body([[1.0, 0.0], [0.0, 1.0]], 4))
    server.add(embedding_body([[0.5, 0.5]], 2))

    result = await embedder.embed(["a", "b", "c"], input_type="query")

    assert result.vectors == [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]
    assert result.usage is not None
    assert result.usage.input_tokens == 6
    assert [b["input"] for b in server.bodies] == [["a", "b"], ["c"]]
    assert all(b["dimensions"] == 2 and b["model"] == "emb" for b in server.bodies)
    assert json.loads(server.requests[0].content)["encoding_format"] in ("base64", "float")


async def test_embeddings_reject_empty_input(server: oa.FakeOpenAI) -> None:
    embedder = OpenAIEmbeddingProvider(
        client(server), model="emb", retry=fast_retry(1), dimensions=None
    )
    from app.core.exceptions import InvalidRequestError

    with pytest.raises(InvalidRequestError):
        await embedder.embed([])
    with pytest.raises(InvalidRequestError):
        await embedder.embed(["ok", "  "])
    assert server.requests == []
