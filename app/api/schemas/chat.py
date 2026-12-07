"""Request/response models for /api/v1/chat."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationError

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
    Part,
    Role,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from app.repositories.conversations import Conversation, StoredMessage
from app.services.chat import NewConversationInput, TurnInput, TurnResult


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

    def to_turn(self) -> TurnInput:
        if isinstance(self.content, str) and not self.content.strip():
            raise InvalidRequestError("Message content must not be empty")
        try:
            message = Message(role=Role.USER, parts=content_parts(self.content))
        except ValidationError as exc:
            raise InvalidRequestError(
                "Invalid message content",
                details={"errors": [e["msg"] for e in exc.errors(include_url=False)]},
            ) from None
        return TurnInput(
            message=message,
            provider=self.provider,
            model=self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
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


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    message: MessageOut = Field(description="The assistant's reply, as stored")
    response_id: str | None

    @classmethod
    def of(cls, result: TurnResult) -> ChatResponse:
        return cls(
            conversation_id=result.conversation_id,
            message=MessageOut.of(result.message),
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


class ChatDoneEvent(BaseModel):
    """``event: done``: the reply was stored."""

    conversation_id: uuid.UUID
    message_id: int
    seq: int
    provider: ProviderName | None
    model: str | None
    finish_reason: FinishReason | None
    usage: UsageOut | None
    response_id: str | None
