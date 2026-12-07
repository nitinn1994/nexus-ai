"""Request/response models for /api/v1/chat."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from app.api.schemas.ai import (
    MAX_TEXT_CHARS,
    Content,
    ImageContent,
    InputModel,
    TextContent,
    UsageOut,
    content_parts,
)
from app.core.config import ProviderName
from app.core.exceptions import InvalidRequestError
from app.providers.types import (
    FinishReason,
    ImagePart,
    Message,
    NamedToolChoice,
    Part,
    Role,
    TextPart,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
)
from app.repositories.conversations import Conversation, StoredMessage
from app.services.chat import NewConversationInput, TurnInput, TurnResult
from app.tools.loop import ToolExecution
from app.tools.registry import ToolRegistry


class NamedToolChoiceIn(InputModel):
    name: str = Field(max_length=64)


class ChatTurnRequest(InputModel):
    content: str | list[Content] = Field(
        description="The user message: plain text, or a list of text/image parts"
    )
    provider: ProviderName | None = Field(
        default=None, description="Default: the conversation's provider (new: AI_PROVIDER)"
    )
    model: str | None = Field(
        default=None,
        max_length=256,
        description="Default: the conversation's model, else the provider's configured model; "
        "others must be in ALLOWED_MODELS",
    )
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, gt=0, le=128_000)
    stream: bool = Field(default=False, description="Reply as server-sent events")
    tools: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Tools the model may call this turn (see GET /api/v1/tools)",
    )
    tool_choice: Literal["auto", "none", "required"] | NamedToolChoiceIn | None = Field(
        default=None,
        description="Default auto. 'required' or a named tool applies to the first model call",
    )

    @model_validator(mode="after")
    def _tool_choice_needs_tools(self) -> ChatTurnRequest:
        if self.tool_choice is not None and not self.tools:
            raise ValueError("'tool_choice' needs 'tools'")
        if isinstance(self.tool_choice, NamedToolChoiceIn) and self.tool_choice.name not in (
            self.tools
        ):
            raise ValueError("'tool_choice' names a tool that is not in 'tools'")
        return self

    def to_turn(self, registry: ToolRegistry) -> TurnInput:
        if isinstance(self.content, str) and not self.content.strip():
            raise InvalidRequestError("Message content must not be empty")
        try:
            message = Message(role=Role.USER, parts=content_parts(self.content))
        except ValidationError as exc:
            raise InvalidRequestError(
                "Invalid message content",
                details={"errors": [e["msg"] for e in exc.errors(include_url=False)]},
            ) from None
        choice: ToolChoice | None = (
            NamedToolChoice(name=self.tool_choice.name)
            if isinstance(self.tool_choice, NamedToolChoiceIn)
            else self.tool_choice
        )
        return TurnInput(
            message=message,
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            tools=tuple(registry.select(self.tools)),
            tool_choice=choice,
        )


class NewChatRequest(ChatTurnRequest):
    """Start a conversation with its first message."""

    system: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    title: str | None = Field(default=None, max_length=200)

    def to_conversation(self) -> NewConversationInput:
        return NewConversationInput(title=self.title, system_prompt=self.system)


# --- responses ------------------------------------------------------------------------------


class ToolCallContent(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any]


class ToolResultContent(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    content: str
    is_error: bool


ContentOut = Annotated[
    TextContent | ImageContent | ToolCallContent | ToolResultContent,
    Field(discriminator="type"),
]


def _content_out(part: Part) -> ContentOut:
    # Provider round-trip data (e.g. thought signatures) is internal and not returned.
    if isinstance(part, TextPart):
        return TextContent.model_construct(text=part.text)
    if isinstance(part, ImagePart):
        return ImageContent.model_construct(
            url=part.url, data_base64=part.data_base64, media_type=part.media_type
        )
    if isinstance(part, ToolCallPart):
        return ToolCallContent(id=part.id, name=part.name, arguments=part.arguments)
    assert isinstance(part, ToolResultPart)
    return ToolResultContent(
        tool_call_id=part.tool_call_id, name=part.name, content=part.content, is_error=part.is_error
    )


class MessageOut(BaseModel):
    id: int
    seq: int
    role: Role
    content: list[ContentOut]
    text: str = Field(description="Concatenated text parts")
    provider: ProviderName | None = None
    model: str | None = None
    finish_reason: FinishReason | None = None
    usage: UsageOut | None = None
    created_at: datetime

    @classmethod
    def of(cls, m: StoredMessage) -> MessageOut:
        return cls(
            id=m.id,
            seq=m.seq,
            role=m.message.role,
            content=[_content_out(p) for p in m.message.parts],
            text=m.message.text,
            provider=m.provider,
            model=m.model,
            finish_reason=m.finish_reason,
            usage=UsageOut.of(m.usage),
            created_at=m.created_at,
        )


class ToolCallTrace(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]
    is_error: bool
    result: str = Field(description="What the model received (possibly truncated)")
    duration_ms: int

    @classmethod
    def of(cls, e: ToolExecution) -> ToolCallTrace:
        return cls(
            id=e.call.id,
            name=e.call.name,
            arguments=e.call.arguments,
            is_error=e.result.is_error,
            result=e.result.content,
            duration_ms=e.duration_ms,
        )


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message: MessageOut = Field(description="The assistant's final reply, as stored")
    tool_calls: list[ToolCallTrace] = Field(description="Tools run during this turn, in order")
    model_calls: int
    usage: UsageOut | None = Field(description="Tokens summed over all model calls of the turn")
    response_id: str | None

    @classmethod
    def of(cls, result: TurnResult) -> ChatResponse:
        return cls(
            conversation_id=result.conversation_id,
            message=MessageOut.of(result.message),
            tool_calls=[ToolCallTrace.of(e) for e in result.executions],
            model_calls=result.model_calls,
            usage=UsageOut.of(result.usage),
            response_id=result.response_id,
        )


class ConversationOut(BaseModel):
    id: uuid.UUID
    title: str | None
    system: str | None
    provider: ProviderName
    model: str | None = Field(description="null: the provider's configured default model")
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut] = Field(description="Oldest first")
    has_more: bool = Field(description="Earlier messages exist; page with ?before=<first seq>")

    @classmethod
    def of(
        cls, c: Conversation, messages: list[StoredMessage], *, has_more: bool
    ) -> ConversationOut:
        return cls(
            id=c.id,
            title=c.title,
            system=c.system_prompt,
            provider=c.provider,
            model=c.model,
            created_at=c.created_at,
            updated_at=c.updated_at,
            messages=[MessageOut.of(m) for m in messages],
            has_more=has_more,
        )


# --- SSE payloads ---------------------------------------------------------------------------


class ToolCallEventOut(BaseModel):
    """``event: tool_call``: the model asked to run a tool (it runs next)."""

    id: str
    name: str
    arguments: dict[str, Any]


class ToolResultEventOut(BaseModel):
    """``event: tool_result``: a tool finished; this is what the model receives."""

    tool_call_id: str
    name: str
    is_error: bool
    content: str
    duration_ms: int


class ChatDoneEvent(BaseModel):
    """``event: done``: the turn was stored."""

    conversation_id: uuid.UUID
    message_id: int
    seq: int
    provider: ProviderName | None
    model: str | None
    finish_reason: FinishReason | None
    model_calls: int
    usage: UsageOut | None = Field(description="Summed over all model calls of the turn")
    response_id: str | None


class ToolInfo(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(description="JSON Schema of the arguments")
    sensitive: bool
