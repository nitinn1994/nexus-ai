from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.providers.types import (
    GenerationRequest,
    ImagePart,
    Message,
    NamedToolChoice,
    Role,
    TextPart,
    ToolCallPart,
    ToolSpec,
)

TOOL = ToolSpec(name="t", description="d", parameters={"type": "object"})


def test_image_part_requires_exactly_one_source() -> None:
    with pytest.raises(ValidationError):
        ImagePart()
    with pytest.raises(ValidationError):
        ImagePart(url="https://x", data_base64="aGk=", media_type="image/png")
    with pytest.raises(ValidationError, match="media_type"):
        ImagePart(data_base64="aGk=")
    assert ImagePart(data_base64="aGk=", media_type="image/png").data_bytes() == b"hi"


@pytest.mark.parametrize(
    ("role", "part"),
    [
        (Role.SYSTEM, ImagePart(url="https://x")),
        (Role.USER, ToolCallPart(id="1", name="t")),
        (Role.TOOL, TextPart(text="x")),
    ],
)
def test_parts_restricted_by_role(role: Role, part: object) -> None:
    with pytest.raises(ValidationError, match="not allowed"):
        Message(role=role, parts=[part])


def test_message_helpers() -> None:
    m = Message(
        role=Role.ASSISTANT,
        parts=[TextPart(text="a"), ToolCallPart(id="1", name="t"), TextPart(text="b")],
    )
    assert m.text == "ab"
    assert [c.id for c in m.tool_calls] == ["1"]


def test_request_validation() -> None:
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[])
    with pytest.raises(ValidationError, match="unknown tool"):
        GenerationRequest(
            messages=[Message.user("x")], tools=[TOOL], tool_choice=NamedToolChoice(name="other")
        )
    with pytest.raises(ValidationError, match="needs at least one tool"):
        GenerationRequest(messages=[Message.user("x")], tool_choice="required")
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[Message.user("x")], temperature=3)


def test_tool_name_validated() -> None:
    with pytest.raises(ValidationError):
        ToolSpec(name="bad name!", description="d", parameters={})
