"""Behavioural contract every ChatProvider adapter must satisfy (SDKs mocked, no network)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from app.core.exceptions import (
    CapabilityNotSupportedError,
    ProviderAuthError,
    ProviderRateLimitError,
)
from app.providers.capabilities import Capability
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    ImagePart,
    Message,
    Role,
    StreamEnd,
    TextDelta,
    ToolCallEvent,
    ToolResultPart,
    ToolSpec,
)
from tests.contract.harness import HARNESSES, ProviderHarness

ORDER_TOOL = ToolSpec(
    name="get_order_status",
    description="Look up an order",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
)


class Answer(BaseModel):
    city: str
    population: int


@pytest.fixture(params=HARNESSES, ids=lambda h: h.name.value)
def harness(request: pytest.FixtureRequest) -> ProviderHarness:
    h: ProviderHarness = request.param()
    return h


def ask(text: str = "Hello", **kw: object) -> GenerationRequest:
    return GenerationRequest(messages=[Message.user(text)], **kw)


async def test_generate_normalizes_text_and_usage(harness: ProviderHarness) -> None:
    harness.add_text("Hi there", input_tokens=12, output_tokens=3)
    result = await harness.make().generate(ask())
    assert result.provider is harness.name
    assert result.text == "Hi there"
    assert result.message.role is Role.ASSISTANT
    assert result.finish_reason is FinishReason.STOP
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (12, 3)
    assert result.usage.total_tokens == 15


async def test_tool_call_round_trip(harness: ProviderHarness) -> None:
    provider = harness.make()
    harness.add_tool_call("call_1", "get_order_status", {"order_id": "A-1"})
    first = await provider.generate(ask("Where is A-1?", tools=[ORDER_TOOL]))

    assert first.finish_reason is FinishReason.TOOL_CALLS
    [call] = first.tool_calls
    assert (call.id, call.name, call.arguments) == (
        "call_1",
        "get_order_status",
        {"order_id": "A-1"},
    )

    # The application executes the tool and sends the result back.
    harness.add_text("It shipped.", input_tokens=20, output_tokens=4)
    history = [
        Message.user("Where is A-1?"),
        first.message,
        Message(
            role=Role.TOOL,
            parts=[
                ToolResultPart(
                    tool_call_id="call_1", name="get_order_status", content='{"status":"shipped"}'
                )
            ],
        ),
    ]
    second = await provider.generate(GenerationRequest(messages=history, tools=[ORDER_TOOL]))
    assert second.text == "It shipped."
    assert harness.last_request_tool_exchange() == (
        "call_1",
        "get_order_status",
        '{"status":"shipped"}',
    )


async def test_stream_yields_deltas_then_end(harness: ProviderHarness) -> None:
    harness.add_stream_text(["Hel", "lo", "!"])
    events = [e async for e in harness.make().stream(ask())]
    deltas = [e.text for e in events if isinstance(e, TextDelta)]
    assert "".join(deltas) == "Hello!"
    assert isinstance(events[-1], StreamEnd)
    assert events[-1].finish_reason is FinishReason.STOP
    assert sum(isinstance(e, StreamEnd) for e in events) == 1


async def test_stream_emits_complete_tool_calls(harness: ProviderHarness) -> None:
    harness.add_stream_tool_call("call_9", "get_order_status", {"order_id": "B-2"})
    events = [e async for e in harness.make().stream(ask(tools=[ORDER_TOOL]))]
    calls = [e.call for e in events if isinstance(e, ToolCallEvent)]
    assert [(c.id, c.arguments) for c in calls] == [("call_9", {"order_id": "B-2"})]
    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.finish_reason is FinishReason.TOOL_CALLS


async def test_structured_output_is_validated(harness: ProviderHarness) -> None:
    harness.add_structured('{"city": "Pune", "population": 7000000}')
    out = await harness.make().generate_structured(ask("Largest city?"), Answer)
    assert out.output == Answer(city="Pune", population=7_000_000)
    assert out.result.provider is harness.name


@pytest.mark.parametrize(
    ("capability", "request_factory", "method"),
    [
        (Capability.TOOL_CALLING, lambda: ask(tools=[ORDER_TOOL]), "generate"),
        (
            Capability.IMAGE_INPUT,
            lambda: GenerationRequest(
                messages=[Message(role=Role.USER, parts=[ImagePart(url="https://x/y.png")])]
            ),
            "generate",
        ),
        (Capability.STREAMING, ask, "stream"),
        (Capability.STRUCTURED_OUTPUT, ask, "structured"),
    ],
)
async def test_missing_capability_fails_before_calling_provider(
    harness: ProviderHarness,
    capability: Capability,
    request_factory: object,
    method: str,
) -> None:
    provider = harness.make(remove=frozenset({capability}))
    req = request_factory()  # type: ignore[operator]
    with pytest.raises(CapabilityNotSupportedError) as exc:
        if method == "stream":
            [e async for e in provider.stream(req)]
        elif method == "structured":
            await provider.generate_structured(req, Answer)
        else:
            await provider.generate(req)
    assert exc.value.details is not None
    assert exc.value.details["missing"] == [capability.value]
    assert harness.request_count == 0


async def test_auth_error_is_translated_and_not_retried(harness: ProviderHarness) -> None:
    harness.add_auth_error()
    with pytest.raises(ProviderAuthError) as exc:
        await harness.make(max_attempts=3).generate(ask())
    assert exc.value.provider == harness.name.value
    assert "sk-" not in exc.value.message
    assert harness.request_count == 1


async def test_rate_limit_is_retried_then_succeeds(harness: ProviderHarness) -> None:
    harness.add_rate_limit()
    harness.add_text("ok", input_tokens=1, output_tokens=1)
    result = await harness.make(max_attempts=2).generate(ask())
    assert result.text == "ok"
    assert harness.request_count == 2


async def test_rate_limit_gives_up_after_max_attempts(harness: ProviderHarness) -> None:
    for _ in range(2):
        harness.add_rate_limit()
    with pytest.raises(ProviderRateLimitError):
        await harness.make(max_attempts=2).generate(ask())
    assert harness.request_count == 2


async def test_stream_open_is_retried_on_rate_limit(harness: ProviderHarness) -> None:
    # Some SDKs send the request lazily on first iteration; adapters must still surface
    # opening errors before any event is yielded, so the retry policy applies.
    harness.add_rate_limit()
    harness.add_stream_text(["ok"])
    events = [e async for e in harness.make(max_attempts=2).stream(ask())]
    assert isinstance(events[-1], StreamEnd)
    assert harness.request_count == 2
