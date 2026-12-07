"""A scripted in-memory ChatProvider for API tests that don't need a real SDK.

It runs through BaseChatProvider, so capability checks, retries and error translation behave
exactly as in real adapters; only the ``_``-hooks are scripted.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from pydantic import BaseModel

from app.core.config import ProviderName
from app.core.exceptions import AppError
from app.providers.base import BaseChatProvider, parse_structured
from app.providers.capabilities import Capability, CapabilityResolver, caps
from app.providers.resilience import RetryPolicy
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    GenerationResult,
    Message,
    Role,
    StreamEnd,
    StreamEvent,
    StructuredResult,
    TextDelta,
    TextPart,
    ToolCallEvent,
    ToolCallPart,
    Usage,
)

ALL = caps(*Capability)


class ScriptedProvider(BaseChatProvider):
    def __init__(
        self,
        name: ProviderName = ProviderName.OPENAI,
        *,
        default_model: str = "default-model",
        capabilities: frozenset[Capability] = ALL,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        super().__init__(
            default_model=default_model,
            capabilities=CapabilityResolver(name, capabilities, overrides or {}),
            retry=RetryPolicy(max_attempts=1, initial_backoff=0, max_backoff=0),
        )
        self.requests: list[GenerationRequest] = []
        self.text = "Hello!"
        self.stream_items: Sequence[str | Exception] = ["Hel", "lo"]
        self.error: Exception | None = None
        # Scripted replies, consumed in order by generate/stream (then ``text`` is used).
        self.replies: list[Message] = []

    def _next_message(self) -> Message:
        return self.replies.pop(0) if self.replies else Message.assistant(self.text)

    def _result(self, model: str, message: Message) -> GenerationResult:
        return GenerationResult(
            provider=self.name,
            model=model,
            message=message,
            finish_reason=FinishReason.TOOL_CALLS if message.tool_calls else FinishReason.STOP,
            usage=Usage(input_tokens=3, output_tokens=2, total_tokens=5),
            response_id="r-1",
        )

    async def _generate(self, request: GenerationRequest, model: str) -> GenerationResult:
        self.requests.append(request)
        if self.error:
            raise self.error
        return self._result(model, self._next_message())

    async def _generate_structured[T: BaseModel](
        self, request: GenerationRequest, model: str, schema: type[T]
    ) -> StructuredResult[T]:
        self.requests.append(request)
        if self.error:
            raise self.error
        output = parse_structured(self.text, schema, provider=self.name.value)
        return StructuredResult[T](
            output=output, result=self._result(model, Message.assistant(self.text))
        )

    async def _open_stream(
        self, request: GenerationRequest, model: str
    ) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        if self.error:
            raise self.error
        reply = self.replies.pop(0) if self.replies else None
        items: list[str | Exception] = (
            ([reply.text] if reply.text else []) if reply else list(self.stream_items)
        )
        calls = reply.tool_calls if reply else []

        async def events() -> AsyncIterator[StreamEvent]:
            for item in items:
                if isinstance(item, Exception):
                    raise item
                yield TextDelta(text=item)
            for call in calls:
                yield ToolCallEvent(call=call)
            yield StreamEnd(
                provider=self.name,
                model=model,
                finish_reason=FinishReason.TOOL_CALLS if calls else FinishReason.STOP,
                usage=Usage(input_tokens=3, output_tokens=2, total_tokens=5),
                response_id="r-1",
            )

        return events()

    def _translate_error(self, exc: Exception) -> AppError | None:
        return None


def tool_calls(*calls: tuple[str, str, dict[str, Any]], text: str = "") -> Message:
    """An assistant message asking for tool calls: ``(call_id, name, arguments)`` each."""
    parts: list[Any] = [TextPart(text=text)] if text else []
    parts += [ToolCallPart(id=i, name=n, arguments=a) for i, n, a in calls]
    return Message(role=Role.ASSISTANT, parts=parts)
