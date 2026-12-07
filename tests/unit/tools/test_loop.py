"""ToolLoop behaviour with a scripted provider and small in-test tools."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import Field

from app.core.config import ProviderName, Settings
from app.core.exceptions import ToolLoopLimitError
from app.providers.registry import ProviderRegistry
from app.providers.types import (
    GenerationRequest,
    Message,
    NamedToolChoice,
    Role,
    TextDelta,
    ToolCallEvent,
    ToolResultPart,
    Usage,
)
from app.services.generation import GenerationService, Target
from app.tools.loop import MAX_CALLS_PER_STEP, LoopResult, LoopSettings, ToolExecution, ToolLoop
from app.tools.registry import Tool, ToolArgs, ToolError
from tests.fakes.scripted_provider import ScriptedProvider, tool_calls


class AddArgs(ToolArgs):
    a: int
    b: int = Field(ge=0)


class SleepArgs(ToolArgs):
    seconds: float


async def add(args: AddArgs) -> dict[str, int]:
    return {"sum": args.a + args.b}


async def sleep(args: SleepArgs) -> str:
    await asyncio.sleep(args.seconds)
    return "slept"


async def fail_expected(_: AddArgs) -> str:
    raise ToolError("Order ORD-1 was not found.")


async def fail_unexpected(_: AddArgs) -> str:
    raise RuntimeError("password=hunter2 in a stack trace")


async def big(_: AddArgs) -> str:
    return "x" * 5_000


TOOLS: dict[str, Tool[Any]] = {
    "add": Tool(name="add", description="Add", args_model=AddArgs, handler=add),
    "sleep": Tool(name="sleep", description="Sleep", args_model=SleepArgs, handler=sleep),
    "lookup": Tool(name="lookup", description="L", args_model=AddArgs, handler=fail_expected),
    "broken": Tool(name="broken", description="B", args_model=AddArgs, handler=fail_unexpected),
    "big": Tool(name="big", description="B", args_model=AddArgs, handler=big),
    "delete": Tool(name="delete", description="D", args_model=AddArgs, handler=add, sensitive=True),
}


@pytest.fixture
def provider() -> ScriptedProvider:
    return ScriptedProvider(ProviderName.OPENAI, default_model="m")


@pytest.fixture
def make_loop(
    provider: ScriptedProvider, settings: Settings
) -> Callable[..., tuple[ToolLoop, Target]]:
    def _make(**kw: Any) -> tuple[ToolLoop, Target]:
        registry = ProviderRegistry({ProviderName.OPENAI: provider}, default=ProviderName.OPENAI)
        generation = GenerationService(registry, settings)
        loop = ToolLoop(generation, LoopSettings(**{"timeout_seconds": 1.0, **kw}))
        return loop, generation.resolve(None, None)

    return _make


REQUEST = GenerationRequest(messages=[Message.user("hi")])


def results_sent(provider: ScriptedProvider, index: int = -1) -> list[ToolResultPart]:
    return [
        p
        for m in provider.requests[index].messages
        if m.role == Role.TOOL
        for p in m.parts
        if isinstance(p, ToolResultPart)
    ]


async def test_no_tools_is_a_single_call(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    out = await loop.run(target, REQUEST)
    assert out.final.text == "Hello!" and out.model_calls == 1 and out.executions == []
    assert [m.message.role for m in out.messages] == [Role.ASSISTANT]
    assert provider.requests[0].tools == []


async def test_tool_round_trip(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    provider.replies = [tool_calls(("c1", "add", {"a": 2, "b": 3}), text="Let me add.")]
    provider.text = "It is 5."
    out = await loop.run(target, REQUEST, [TOOLS["add"]])

    assert out.final.text == "It is 5." and out.model_calls == 2
    assert [m.message.role for m in out.messages] == [Role.ASSISTANT, Role.TOOL, Role.ASSISTANT]
    assert [t.name for t in provider.requests[0].tools] == ["add"]
    sent = results_sent(provider)
    assert sent == [ToolResultPart(tool_call_id="c1", name="add", content='{"sum": 5}')]
    # The second request carries the whole exchange after the original messages.
    roles = [m.role for m in provider.requests[1].messages]
    assert roles == [Role.USER, Role.ASSISTANT, Role.TOOL]
    assert out.usage == Usage(input_tokens=6, output_tokens=4, total_tokens=10)
    assert out.messages[0].usage == Usage(input_tokens=3, output_tokens=2, total_tokens=5)


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (("nope", {}), "Unknown tool 'nope'. Available: add."),
        (("add", {"a": "x", "b": -1}), "Invalid arguments: a: Input should be a valid integer"),
        (("add", {"a": 1}), "Invalid arguments: b: Field required"),
        (("add", {"a": 1, "b": 1, "c": 1}), "Invalid arguments: c: Extra inputs are not permitted"),
    ],
)
async def test_bad_calls_are_fed_back_not_raised(
    make_loop: Callable[..., tuple[ToolLoop, Target]],
    provider: ScriptedProvider,
    call: tuple[str, dict[str, Any]],
    expected: str,
) -> None:
    loop, target = make_loop()
    provider.replies = [tool_calls(("c1", *call))]
    out = await loop.run(target, REQUEST, [TOOLS["add"]])
    result = results_sent(provider)[0]
    assert result.is_error and result.content.startswith(expected)
    assert out.final.text == "Hello!"


async def test_model_corrects_invalid_arguments(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    provider.replies = [
        tool_calls(("c1", "add", {"a": 1, "b": -5})),
        tool_calls(("c2", "add", {"a": 1, "b": 5})),
    ]
    out = await loop.run(target, REQUEST, [TOOLS["add"]])
    assert [e.result.is_error for e in out.executions] == [True, False]
    assert out.executions[1].result.content == '{"sum": 6}' and out.model_calls == 3


async def test_non_object_arguments(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    from app.providers.types import ToolCallPart

    loop, target = make_loop()
    raw = ToolCallPart.from_json("c1", "add", "[1, 2]")
    provider.replies = [Message(role=Role.ASSISTANT, parts=[raw])]
    await loop.run(target, REQUEST, [TOOLS["add"]])
    assert results_sent(provider)[0].content == "Invalid arguments: expected a JSON object."


@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        ("lookup", "Order ORD-1 was not found."),
        ("broken", "The tool failed unexpectedly."),
        ("delete", "This tool needs human approval and cannot run here."),
    ],
)
async def test_handler_outcomes(
    make_loop: Callable[..., tuple[ToolLoop, Target]],
    provider: ScriptedProvider,
    tool: str,
    expected: str,
) -> None:
    loop, target = make_loop()
    provider.replies = [tool_calls(("c1", tool, {"a": 1, "b": 1}))]
    await loop.run(target, REQUEST, [TOOLS[tool]])
    result = results_sent(provider)[0]
    assert result.is_error and result.content == expected
    assert "hunter2" not in result.content


async def test_timeout(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop(timeout_seconds=0.05)
    provider.replies = [tool_calls(("c1", "sleep", {"seconds": 5}))]
    started = time.perf_counter()
    await loop.run(target, REQUEST, [TOOLS["sleep"]])
    assert time.perf_counter() - started < 1
    assert results_sent(provider)[0].content == "The tool timed out after 0.05 seconds."


async def test_parallel_calls_run_concurrently_and_keep_order(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    provider.replies = [
        tool_calls(
            ("c1", "sleep", {"seconds": 0.2}),
            ("c2", "add", {"a": 1, "b": 1}),
            ("c3", "sleep", {"seconds": 0.2}),
        )
    ]
    started = time.perf_counter()
    out = await loop.run(target, REQUEST, [TOOLS["sleep"], TOOLS["add"]])
    assert time.perf_counter() - started < 0.35
    assert [r.tool_call_id for r in results_sent(provider)] == ["c1", "c2", "c3"]
    assert len(out.messages[1].message.parts) == 3  # one tool message with all results


async def test_too_many_calls_in_one_response(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    n = MAX_CALLS_PER_STEP + 2
    provider.replies = [tool_calls(*((f"c{i}", "add", {"a": i, "b": 0}) for i in range(n)))]
    await loop.run(target, REQUEST, [TOOLS["add"]])
    errors = [r.is_error for r in results_sent(provider)]
    assert errors == [False] * MAX_CALLS_PER_STEP + [True, True]


async def test_results_are_truncated(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop(max_result_chars=1_000)
    provider.replies = [tool_calls(("c1", "big", {"a": 1, "b": 1}))]
    await loop.run(target, REQUEST, [TOOLS["big"]])
    content = results_sent(provider)[0].content
    assert len(content) == 1_000 + len("\n[truncated]") and content.endswith("[truncated]")


async def test_iteration_limit(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop(max_iterations=3)
    provider.replies = [tool_calls((f"c{i}", "add", {"a": 1, "b": 1})) for i in range(5)]
    with pytest.raises(ToolLoopLimitError) as info:
        await loop.run(target, REQUEST, [TOOLS["add"]])
    assert info.value.status_code == 502 and info.value.details == {"max_iterations": 3}
    assert len(provider.requests) == 3  # tools of the last allowed call were not run


async def test_forced_tool_choice_applies_to_first_call_only(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    provider.replies = [tool_calls(("c1", "add", {"a": 1, "b": 1}))]
    await loop.run(target, REQUEST, [TOOLS["add"]], NamedToolChoice(name="add"))
    assert provider.requests[0].tool_choice == NamedToolChoice(name="add")
    assert provider.requests[1].tool_choice is None
    assert [t.name for t in provider.requests[1].tools] == ["add"]


async def test_stream_events_in_order(
    make_loop: Callable[..., tuple[ToolLoop, Target]], provider: ScriptedProvider
) -> None:
    loop, target = make_loop()
    provider.replies = [
        tool_calls(("c1", "add", {"a": 2, "b": 2}), text="Checking. "),
        Message.assistant("Four."),
    ]
    items = [i async for i in loop.stream(target, REQUEST, [TOOLS["add"]])]
    kinds = [type(i).__name__ for i in items]
    assert kinds == ["TextDelta", "ToolCallEvent", "ToolExecution", "TextDelta", "LoopResult"]
    assert isinstance(items[0], TextDelta) and isinstance(items[1], ToolCallEvent)
    assert isinstance(items[2], ToolExecution) and items[2].result.content == '{"sum": 4}'
    result = items[-1]
    assert isinstance(result, LoopResult)
    assert result.final.text == "Four." and result.model_calls == 2
    first = result.messages[0].message
    assert first.text == "Checking. " and first.tool_calls[0].id == "c1"
