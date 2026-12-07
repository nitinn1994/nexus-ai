"""Request/response models for /api/v1/ai/*."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.config import ProviderName
from app.core.exceptions import InvalidRequestError
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    GenerationResult,
    ImagePart,
    Message,
    Part,
    Role,
    TextPart,
    Usage,
)

MAX_TEXT_CHARS = 200_000
MAX_MESSAGES = 200
# 5 MiB image as base64 (4/3 expansion). Larger images should be passed by URL.
MAX_IMAGE_BASE64_CHARS = 7_000_000


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextContent(InputModel):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class ImageContent(InputModel):
    """An image by URL (provider-dependent: https, s3:// or gs://) or inline base64 data."""

    type: Literal["image"] = "image"
    url: str | None = Field(default=None, max_length=4096)
    data_base64: str | None = Field(default=None, max_length=MAX_IMAGE_BASE64_CHARS)
    media_type: Literal["image/png", "image/jpeg", "image/gif", "image/webp"] | None = None


Content = Annotated[TextContent | ImageContent, Field(discriminator="type")]


class InputMessage(InputModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[Content] = Field(
        description="Plain text, or a list of text/image parts (images: user messages only)"
    )

    def to_domain(self) -> Message:
        return Message(role=Role(self.role), parts=content_parts(self.content))


def content_parts(content: str | list[TextContent | ImageContent]) -> list[Part]:
    if isinstance(content, str):
        return [TextPart(text=content)]
    return [
        TextPart(text=c.text)
        if isinstance(c, TextContent)
        else ImagePart(url=c.url, data_base64=c.data_base64, media_type=c.media_type)
        for c in content
    ]


class GenerateRequest(InputModel):
    """Give either ``prompt`` (one user turn) or ``messages`` (a full transcript)."""

    prompt: str | None = Field(default=None, min_length=1, max_length=MAX_TEXT_CHARS)
    system: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    messages: list[InputMessage] | None = Field(default=None, min_length=1, max_length=MAX_MESSAGES)
    provider: ProviderName | None = Field(default=None, description="Default: AI_PROVIDER")
    model: str | None = Field(
        default=None,
        max_length=256,
        description="Default: the provider's configured model; others must be in ALLOWED_MODELS",
    )
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_output_tokens: int | None = Field(default=None, gt=0, le=128_000)

    @model_validator(mode="after")
    def _prompt_xor_messages(self) -> GenerateRequest:
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("Provide exactly one of 'prompt' or 'messages'")
        return self

    def to_domain(self) -> GenerationRequest:
        """Build the provider-neutral request. Domain rules (e.g. images only in user turns)
        surface as 400 invalid_request."""
        try:
            messages: list[Message] = []
            if self.system:
                messages.append(Message.system(self.system))
            if self.prompt is not None:
                messages.append(Message.user(self.prompt))
            else:
                assert self.messages is not None
                messages.extend(m.to_domain() for m in self.messages)
            return GenerationRequest(
                messages=messages,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        except ValidationError as exc:
            raise InvalidRequestError(
                "Invalid message content",
                details={"errors": [e["msg"] for e in exc.errors(include_url=False)]},
            ) from None


class StructuredRequest(GenerateRequest):
    schema_name: str = Field(max_length=64, description="Output schema; see GET /api/v1/ai/schemas")


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int | None = None

    @classmethod
    def of(cls, usage: Usage | None) -> UsageOut | None:
        return cls.model_validate(usage.model_dump()) if usage else None


class GenerateResponse(BaseModel):
    provider: ProviderName
    model: str
    text: str
    finish_reason: FinishReason
    usage: UsageOut | None
    response_id: str | None

    @classmethod
    def of(cls, result: GenerationResult) -> GenerateResponse:
        return cls(
            provider=result.provider,
            model=result.model,
            text=result.text,
            finish_reason=result.finish_reason,
            usage=UsageOut.of(result.usage),
            response_id=result.response_id,
        )


class StructuredResponse(BaseModel):
    schema_name: str
    output: dict[str, Any]
    provider: ProviderName
    model: str
    finish_reason: FinishReason
    usage: UsageOut | None
    response_id: str | None


class SchemaInfo(BaseModel):
    description: str
    json_schema: dict[str, Any]


# --- SSE payloads (documented here; sent as `event: <name>` + `data: <json>`) -----------------


class DeltaEvent(BaseModel):
    """``event: delta``: a chunk of generated text."""

    text: str


class DoneEvent(BaseModel):
    """``event: done``: final event of a successful stream."""

    provider: ProviderName
    model: str
    finish_reason: FinishReason
    usage: UsageOut | None
    response_id: str | None
