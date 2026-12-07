from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, Field

from app.core.exceptions import InvalidRequestError
from app.tools.registry import Tool, ToolArgs, ToolRegistry, portable_schema


class Inner(BaseModel):
    code: str = Field(description="A code")


class Args(ToolArgs):
    title: str = Field(description="A field that is literally called title")
    inner: Inner
    maybe: int | None = Field(default=None, ge=0, description="optional")
    many: list[Inner] = Field(default_factory=list)


async def noop(_: Any) -> str:
    return "ok"


def make(name: str, *, sensitive: bool = False) -> Tool[Any]:
    return Tool(name=name, description="d", args_model=Args, handler=noop, sensitive=sensitive)


def test_portable_schema() -> None:
    schema = portable_schema(Args.model_json_schema())
    assert schema == {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"type": "string", "description": "A field that is literally called title"},
            "inner": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "A code"}},
                "required": ["code"],
            },
            "maybe": {"type": "integer", "minimum": 0, "default": None, "description": "optional"},
            "many": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "description": "A code"}},
                    "required": ["code"],
                },
            },
        },
        "required": ["title", "inner"],
    }


def test_portable_schema_keeps_real_unions() -> None:
    schema = {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}
    assert portable_schema(schema) == schema


def test_select() -> None:
    registry = ToolRegistry([make("a"), make("b"), make("danger", sensitive=True)])
    assert [t.name for t in registry.select(["b", "a", "b"])] == ["b", "a"]
    with pytest.raises(InvalidRequestError) as info:
        registry.select(["a", "zzz"])
    assert info.value.details == {"available": ["a", "b", "danger"]}
    with pytest.raises(InvalidRequestError, match="approval"):
        registry.select(["danger"])
    assert registry.select(["danger"], allow_sensitive=True)[0].name == "danger"


def test_register_rejects_duplicates_and_bad_names() -> None:
    registry = ToolRegistry([make("a")])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(make("a"))
    with pytest.raises(ValueError, match="pattern"):
        registry.register(make("has space"))
