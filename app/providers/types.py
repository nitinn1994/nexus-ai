"""Provider-neutral domain model.

Every adapter converts these types to and from its SDK. Nothing here imports a provider SDK.
"""

from __future__ import annotations

import base64
import json
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import ProviderName


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TextPart(_Frozen):
    type: Literal["text"] = "text"
    text: str


class ImagePart(_Frozen):
    """An image given either by URL or by inline base64 data (exactly one)."""

    type: Literal["image"] = "image"
    url: str | None = None
    data_base64: str | None = None
    media_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"] | None = None

    @model_validator(mode="after")
    def _one_source(self) -> ImagePart:
        if (self.url is None) == (self.data_base64 is None):
            raise ValueError("ImagePart needs exactly one of 'url' or 'data_base64'")
        if self.data_base64 is not None and self.media_type is None:
            raise ValueError("ImagePart with inline data needs 'media_type'")
        return self

    def data_bytes(self) -> bytes:
        if self.data_base64 is None:
            raise ValueError("ImagePart has no inline data")
        return base64.b64decode(self.data_base64, validate=True)


class ToolCallPart(_Frozen):
    """A model's request to call a tool. The application decides whether to execute it.

    ``raw_arguments`` is set (and ``arguments`` empty) when the model produced arguments that
    are not a JSON object, so the tool loop can report the problem back to the model.

    ``provider_data`` holds opaque values a provider requires to be sent back unchanged with
    this call on the next turn, keyed ``"<provider>.<name>"`` (e.g. Gemini thought signatures).
    Other providers ignore it. It is plain JSON so it can be stored with the conversation.
    """

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None
    provider_data: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_json(cls, call_id: str, name: str, raw: str) -> ToolCallPart:
        """Build from a JSON argument string; keep ``raw`` if it is not a JSON object."""
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return cls(id=call_id, name=name, arguments=parsed)
        return cls(id=call_id, name=name, raw_arguments=raw)


class ToolResultPart(_Frozen):
    """Result of executing a tool. ``name`` is required by some providers (Vertex)."""

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


Part = Annotated[TextPart | ImagePart | ToolCallPart | ToolResultPart, Field(discriminator="type")]


class Message(_Frozen):
    role: Role
    parts: list[Part] = Field(min_length=1)

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role=Role.SYSTEM, parts=[TextPart(text=text)])

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role=Role.USER, parts=[TextPart(text=text)])

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls(role=Role.ASSISTANT, parts=[TextPart(text=text)])

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    @property
    def tool_calls(self) -> list[ToolCallPart]:
        return [p for p in self.parts if isinstance(p, ToolCallPart)]

    @model_validator(mode="after")
    def _parts_allowed_for_role(self) -> Message:
        allowed: dict[Role, tuple[type[BaseModel], ...]] = {
            Role.SYSTEM: (TextPart,),
            Role.USER: (TextPart, ImagePart),
            Role.ASSISTANT: (TextPart, ToolCallPart),
            Role.TOOL: (ToolResultPart,),
        }
        for part in self.parts:
            if not isinstance(part, allowed[self.role]):
                raise ValueError(f"{part.type!r} parts are not allowed in {self.role} messages")
        return self


class ToolSpec(_Frozen):
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_\-]{0,63}$")
    description: str = Field(min_length=1, max_length=1024)
    parameters: dict[str, Any] = Field(description="JSON Schema (type: object) for the arguments")


class NamedToolChoice(_Frozen):
    name: str


ToolChoice = Literal["auto", "none", "required"] | NamedToolChoice


class GenerationRequest(_Frozen):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None  # None -> provider's configured default
    tools: list[ToolSpec] = Field(default_factory=list)
    tool_choice: ToolChoice | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _tool_choice_needs_tools(self) -> GenerationRequest:
        if isinstance(self.tool_choice, NamedToolChoice) and self.tool_choice.name not in {
            t.name for t in self.tools
        }:
            raise ValueError(f"tool_choice names unknown tool {self.tool_choice.name!r}")
        if self.tool_choice in ("required",) and not self.tools:
            raise ValueError("tool_choice 'required' needs at least one tool")
        return self

    @property
    def has_images(self) -> bool:
        return any(isinstance(p, ImagePart) for m in self.messages for p in m.parts)


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    OTHER = "other"


class Usage(_Frozen):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int | None = None


class GenerationResult(_Frozen):
    provider: ProviderName
    model: str
    message: Message
    finish_reason: FinishReason
    usage: Usage | None = None
    response_id: str | None = None

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> list[ToolCallPart]:
        return self.message.tool_calls


class StructuredResult[T: BaseModel](_Frozen):
    output: T
    result: GenerationResult


# --- Streaming ------------------------------------------------------------------------------
# Errors are raised from the iterator (as AppError subclasses), not yielded as events.


class TextDelta(_Frozen):
    type: Literal["text_delta"] = "text_delta"
    text: str


class ToolCallEvent(_Frozen):
    """Emitted once per tool call, when its arguments are complete."""

    type: Literal["tool_call"] = "tool_call"
    call: ToolCallPart


class StreamEnd(_Frozen):
    type: Literal["end"] = "end"
    provider: ProviderName
    model: str
    finish_reason: FinishReason
    usage: Usage | None = None
    response_id: str | None = None


StreamEvent = Annotated[TextDelta | ToolCallEvent | StreamEnd, Field(discriminator="type")]


# --- Embeddings -----------------------------------------------------------------------------


class EmbeddingResult(_Frozen):
    provider: ProviderName
    model: str
    vectors: list[list[float]]
    usage: Usage | None = None
