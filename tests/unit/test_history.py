from __future__ import annotations

from app.providers.types import (
    ImagePart,
    Message,
    Role,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from app.services.history import IMAGE_COST_CHARS, message_cost, trim_history


def turn(n: int, size: int = 10) -> list[Message]:
    return [Message.user(f"{n}".ljust(size, "u")), Message.assistant(f"{n}".ljust(size, "a"))]


def texts(messages: list[Message]) -> list[str]:
    return [m.text[0] + m.role.value[0] for m in messages]


def test_everything_fits() -> None:
    history = turn(1) + turn(2)
    assert trim_history(history, max_messages=10, max_chars=1_000) == history


def test_empty_history() -> None:
    assert trim_history([], max_messages=10, max_chars=1_000) == []


def test_drops_oldest_whole_turns_by_chars() -> None:
    history = turn(1) + turn(2) + turn(3)  # 20 chars per turn
    assert texts(trim_history(history, max_messages=10, max_chars=45)) == ["2u", "2a", "3u", "3a"]


def test_drops_oldest_whole_turns_by_count() -> None:
    history = turn(1) + turn(2) + turn(3)
    # 3 messages fit, but cutting mid-turn would start with an assistant message.
    assert texts(trim_history(history, max_messages=3, max_chars=1_000)) == ["3u", "3a"]


def test_result_always_starts_with_user() -> None:
    history = [Message.assistant("orphan"), *turn(1)]
    assert trim_history(history, max_messages=10, max_chars=1_000)[0].role == Role.USER


def test_latest_turn_too_big_gives_empty_history() -> None:
    assert trim_history(turn(1, size=500), max_messages=10, max_chars=100) == []


def test_tool_exchange_is_kept_or_dropped_with_its_turn() -> None:
    call = ToolCallPart(id="c1", name="lookup", arguments={"q": "x"})
    tool_turn = [
        Message.user("find x"),
        Message(role=Role.ASSISTANT, parts=[call]),
        Message(
            role=Role.TOOL,
            parts=[ToolResultPart(tool_call_id="c1", name="lookup", content="r" * 50)],
        ),
        Message.assistant("found"),
    ]
    history = tool_turn + turn(2)
    trimmed = trim_history(history, max_messages=10, max_chars=40)
    assert texts(trimmed) == ["2u", "2a"]  # never starts with the tool result
    assert trim_history(history, max_messages=10, max_chars=1_000) == history


def test_message_cost() -> None:
    call = ToolCallPart(id="c", name="abc", arguments={"a": 1})
    assert message_cost(Message(role=Role.ASSISTANT, parts=[TextPart(text="hello"), call])) == (
        5 + 3 + len('{"a": 1}')
    )
    image = Message(role=Role.USER, parts=[ImagePart(url="https://x/y.png")])
    assert message_cost(image) == IMAGE_COST_CHARS
    raw = ToolCallPart(id="c", name="f", raw_arguments="{bad")
    assert message_cost(Message(role=Role.ASSISTANT, parts=[raw])) == 1 + 4
