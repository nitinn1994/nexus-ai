"""Tool definitions and the registry.

A tool is a Pydantic argument model, an async handler and a ``sensitive`` flag. Providers only
ever see the JSON Schema declaration; the application validates arguments and runs the handler
(ADR-0003).
"""

from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.core.exceptions import InvalidRequestError
from app.providers.types import ToolSpec

ToolOutput = BaseModel | dict[str, Any] | list[Any] | str


class ToolArgs(BaseModel):
    """Base for argument models: unknown arguments are reported back to the model."""

    model_config = ConfigDict(extra="forbid")


class ToolError(Exception):
    """An expected failure (e.g. unknown order id). The message is sent to the model."""


@dataclass(frozen=True)
class Tool[A: BaseModel]:
    name: str
    description: str
    args_model: type[A]
    handler: Callable[[A], Awaitable[ToolOutput]]
    # Sensitive tools change data or have side effects. They run only where a human can approve
    # them (the agent, Phase 10); chat cannot select them.
    sensitive: bool = False

    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=portable_schema(self.args_model.model_json_schema()),
        )


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool[Any]] = ()) -> None:
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        tool.spec()  # validates the name and schema early
        self._tools[tool.name] = tool

    def all(self) -> list[Tool[Any]]:
        return list(self._tools.values())

    def select(self, names: Sequence[str], *, allow_sensitive: bool = False) -> list[Tool[Any]]:
        """Tools by name, for one request. Unknown or (here) disallowed names are a 400."""
        unknown = [n for n in names if n not in self._tools]
        if unknown:
            raise InvalidRequestError(
                f"Unknown tool(s): {', '.join(unknown)}",
                details={"available": sorted(self._tools)},
            )
        tools = [self._tools[n] for n in dict.fromkeys(names)]
        sensitive = [t.name for t in tools if t.sensitive]
        if sensitive and not allow_sensitive:
            raise InvalidRequestError(
                f"Tool(s) {', '.join(sensitive)} need human approval and are not available here"
            )
        return tools


def portable_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Pydantic JSON Schema reduced to the subset every provider accepts.

    - ``$ref``/``$defs`` are inlined (tool argument models are never recursive).
    - ``anyOf: [X, null]`` (an optional field) becomes ``X``; optional fields are not in
      ``required``, and the argument model still accepts null.
    - ``title`` keys are dropped (noise for the model; descriptions carry the meaning).
    """
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            merged = {**copy.deepcopy(defs[name]), **{k: v for k, v in node.items() if k != "$ref"}}
            return walk(merged)
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o != {"type": "null"}]
            if len(options) == 1 and len(options) < len(node["anyOf"]):
                rest = {k: v for k, v in node.items() if k != "anyOf"}
                return walk({**options[0], **rest})
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "properties":  # keys here are field names, not schema keywords
                out[key] = {name: walk(sub) for name, sub in value.items()}
            elif key not in ("title", "$defs"):
                out[key] = walk(value)
        return out

    result: dict[str, Any] = walk(schema)
    return result
