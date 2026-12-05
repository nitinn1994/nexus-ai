"""Conversion between the neutral domain model and the OpenAI Responses API.

Shared by the OpenAI and Azure OpenAI adapters (both use the ``openai`` SDK's Responses API).
Request items are plain dicts matching the SDK's TypedDict params (verified against
openai 3.65: EasyInputMessageParam, ResponseFunctionToolCallParam, FunctionCallOutput,
FunctionToolParam, ResponseInputImageParam).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from openai.types.responses import Response, ResponseStreamEvent

from app.core.config import ProviderName
from app.core.exceptions import ProviderError, ProviderRateLimitError
from app.providers.types import (
    FinishReason,
    GenerationRequest,
    GenerationResult,
    ImagePart,
    Message,
    NamedToolChoice,
    Part,
    Role,
    StreamEnd,
    StreamEvent,
    TextDelta,
    TextPart,
    ToolCallEvent,
    ToolCallPart,
    ToolResultPart,
    Usage,
)

# --- request --------------------------------------------------------------------------------


def build_params(request: GenerationRequest, model: str) -> dict[str, Any]:
    """Keyword arguments for ``client.responses.create`` / ``parse``.

    ``store=False``: conversation state is owned by the application (ADR-0002).
    """
    params: dict[str, Any] = {
        "model": model,
        "input": to_input_items(request.messages),
        "store": False,
    }
    if request.tools:
        params["tools"] = [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                # Non-strict: arguments are validated by the application's tool registry.
                "strict": False,
            }
            for t in request.tools
        ]
    if request.tool_choice is not None:
        params["tool_choice"] = (
            {"type": "function", "name": request.tool_choice.name}
            if isinstance(request.tool_choice, NamedToolChoice)
            else request.tool_choice
        )
    if request.temperature is not None:
        params["temperature"] = request.temperature
    if request.max_output_tokens is not None:
        params["max_output_tokens"] = request.max_output_tokens
    return params


def to_input_items(messages: list[Message]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        match message.role:
            case Role.SYSTEM:
                items.append({"type": "message", "role": "system", "content": message.text})
            case Role.USER:
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": [_user_content(p) for p in message.parts],
                    }
                )
            case Role.ASSISTANT:
                if message.text:
                    items.append({"type": "message", "role": "assistant", "content": message.text})
                items.extend(
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.raw_arguments
                        if call.raw_arguments is not None
                        else json.dumps(call.arguments),
                    }
                    for call in message.tool_calls
                )
            case Role.TOOL:
                items.extend(
                    {
                        "type": "function_call_output",
                        "call_id": part.tool_call_id,
                        "output": part.content,
                    }
                    for part in message.parts
                    if isinstance(part, ToolResultPart)
                )
    return items


def _user_content(part: Part) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "input_text", "text": part.text}
    if isinstance(part, ImagePart):
        url = part.url or f"data:{part.media_type};base64,{part.data_base64}"
        return {"type": "input_image", "image_url": url, "detail": "auto"}
    raise ValueError(f"Unsupported user part {part.type!r}")  # guarded by Message validation


# --- response -------------------------------------------------------------------------------


def parse_arguments(call_id: str, name: str, raw: str) -> ToolCallPart:
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return ToolCallPart(id=call_id, name=name, arguments=parsed)
    return ToolCallPart(id=call_id, name=name, raw_arguments=raw)


def message_from_response(response: Response) -> tuple[Message, bool]:
    """Return (assistant message, refused?)."""
    parts: list[Part] = []
    refused = False
    for item in response.output:
        if item.type == "message":
            for content in item.content:
                if content.type == "output_text":
                    parts.append(TextPart(text=content.text))
                elif content.type == "refusal":
                    refused = True
                    parts.append(TextPart(text=content.refusal))
        elif item.type == "function_call":
            parts.append(parse_arguments(item.call_id, item.name, item.arguments))
        # Other item types (reasoning, built-in tool calls) are not part of the neutral model.
    if not parts:
        parts.append(TextPart(text=""))
    return Message(role=Role.ASSISTANT, parts=parts), refused


def finish_reason(response: Response, message: Message, refused: bool) -> FinishReason:
    if response.status == "failed":
        raise response_failed_error(response)
    if message.tool_calls:
        return FinishReason.TOOL_CALLS
    if refused:
        return FinishReason.CONTENT_FILTER
    if response.status == "incomplete":
        reason = response.incomplete_details.reason if response.incomplete_details else None
        return {
            "max_output_tokens": FinishReason.LENGTH,
            "content_filter": FinishReason.CONTENT_FILTER,
        }.get(reason or "", FinishReason.OTHER)
    return FinishReason.STOP


def usage_from_response(response: Response) -> Usage | None:
    u = response.usage
    if u is None:
        return None
    cached = u.input_tokens_details.cached_tokens if u.input_tokens_details else None
    return Usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        total_tokens=u.total_tokens,
        cached_input_tokens=cached,
    )


def result_from_response(response: Response, provider: ProviderName) -> GenerationResult:
    message, refused = message_from_response(response)
    return GenerationResult(
        provider=provider,
        model=response.model,
        message=message,
        finish_reason=finish_reason(response, message, refused),
        usage=usage_from_response(response),
        response_id=response.id,
    )


def response_failed_error(response: Response) -> ProviderError:
    err = response.error
    message = err.message if err else "Provider reported the response as failed"
    if err and err.code == "rate_limit_exceeded":
        return ProviderRateLimitError(message)
    return ProviderError(message, details={"code": err.code} if err else None)


# --- streaming ------------------------------------------------------------------------------


async def map_stream(
    events: AsyncIterator[ResponseStreamEvent], provider: ProviderName
) -> AsyncIterator[StreamEvent]:
    """Translate Responses streaming events into neutral events.

    Tool calls are emitted once complete (``response.output_item.done``), so consumers never
    have to assemble argument deltas.
    """
    saw_tool_call = False
    async for event in events:
        match event.type:
            case "response.output_text.delta" | "response.refusal.delta":
                if event.delta:
                    yield TextDelta(text=event.delta)
            case "response.output_item.done" if event.item.type == "function_call":
                saw_tool_call = True
                item = event.item
                yield ToolCallEvent(call=parse_arguments(item.call_id, item.name, item.arguments))
            case "response.completed" | "response.incomplete":
                response = event.response
                message, refused = message_from_response(response)
                reason = finish_reason(response, message, refused)
                if saw_tool_call:
                    reason = FinishReason.TOOL_CALLS
                yield StreamEnd(
                    provider=provider,
                    model=response.model,
                    finish_reason=reason,
                    usage=usage_from_response(response),
                    response_id=response.id,
                )
                return
            case "response.failed":
                raise response_failed_error(event.response)
            case "error":
                if event.code == "rate_limit_exceeded":
                    raise ProviderRateLimitError(event.message)
                raise ProviderError(event.message, details={"code": event.code})
            case _:
                continue
    raise ProviderError("Stream ended before the response completed")
