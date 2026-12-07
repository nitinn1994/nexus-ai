"""Conversion between the neutral domain model and the Bedrock Converse API.

Request/response shapes verified against the bedrock-runtime service model in botocore 1.44
(``Converse`` / ``ConverseStream`` input and output shapes).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from app.core.config import ProviderName
from app.core.exceptions import (
    CapabilityNotSupportedError,
    InvalidRequestError,
    ModelOutputError,
    ProviderError,
)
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

PROVIDER = ProviderName.BEDROCK

_IMAGE_FORMATS = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/gif": "gif",
    "image/webp": "webp",
}

_STOP_REASONS = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "model_context_window_exceeded": FinishReason.LENGTH,
    "guardrail_intervened": FinishReason.CONTENT_FILTER,
    "content_filtered": FinishReason.CONTENT_FILTER,
}
_MALFORMED = {"malformed_model_output", "malformed_tool_use"}


# --- request --------------------------------------------------------------------------------


def build_params(
    request: GenerationRequest,
    model: str,
    *,
    guardrail: tuple[str, str] | None = None,
    output_schema: tuple[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Keyword arguments for ``client.converse`` / ``client.converse_stream``."""
    system, messages = to_converse_messages(request.messages, tools_declared=bool(request.tools))
    params: dict[str, Any] = {"modelId": model, "messages": messages}
    if system:
        params["system"] = system

    inference: dict[str, Any] = {}
    if request.max_output_tokens is not None:
        inference["maxTokens"] = request.max_output_tokens
    if request.temperature is not None:
        inference["temperature"] = request.temperature
    if inference:
        params["inferenceConfig"] = inference

    if request.tools:
        tool_config: dict[str, Any] = {
            "tools": [
                {
                    "toolSpec": {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": {"json": t.parameters},
                    }
                }
                for t in request.tools
            ]
        }
        choice = _tool_choice(request)
        if choice is not None:
            tool_config["toolChoice"] = choice
        params["toolConfig"] = tool_config

    if guardrail is not None:
        params["guardrailConfig"] = {
            "guardrailIdentifier": guardrail[0],
            "guardrailVersion": guardrail[1],
        }

    if output_schema is not None:
        name, schema = output_schema
        params["outputConfig"] = {
            "textFormat": {
                "type": "json_schema",
                "structure": {"jsonSchema": {"schema": json.dumps(schema), "name": name}},
            }
        }
    return params


def _tool_choice(request: GenerationRequest) -> dict[str, Any] | None:
    choice = request.tool_choice
    if choice is None:
        return None
    if isinstance(choice, NamedToolChoice):
        return {"tool": {"name": choice.name}}
    match choice:
        case "auto":
            return {"auto": {}}
        case "required":
            return {"any": {}}
        case _:  # "none"
            # Converse ToolChoice only offers auto | any | tool. Dropping the tools instead would
            # silently change behaviour (and Bedrock rejects tool history without toolConfig).
            raise CapabilityNotSupportedError(
                "Bedrock Converse does not support tool_choice 'none'; omit the tools instead",
                provider=PROVIDER.value,
            )


def to_converse_messages(
    messages: list[Message], *, tools_declared: bool = True
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (system blocks, conversation messages).

    Converse expects alternating user/assistant turns and carries tool results inside a *user*
    message, so consecutive messages that map to the same role are merged.

    Converse rejects ``toolUse``/``toolResult`` blocks unless the request has a ``toolConfig``.
    When the history holds an earlier tool exchange but this request declares no tools (e.g. a
    later chat turn without tools), the exchange is sent as text instead, so the model still
    sees what was called and what it returned.
    """
    system: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for message in messages:
        match message.role:
            case Role.SYSTEM:
                if message.text:
                    system.append({"text": message.text})
                continue
            case Role.USER:
                role, content = "user", [_user_block(p) for p in message.parts]
            case Role.ASSISTANT:
                role, content = "assistant", _assistant_blocks(message, tools_declared)
            case Role.TOOL:
                role = "user"
                content = [
                    _tool_result_block(p) if tools_declared else {"text": _result_as_text(p)}
                    for p in message.parts
                    if isinstance(p, ToolResultPart)
                ]
        if not content:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(content)
        else:
            out.append({"role": role, "content": content})
    return system, out


def _user_block(part: Part) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"text": part.text}
    if isinstance(part, ImagePart):
        return {"image": _image_block(part)}
    raise ValueError(f"Unsupported user part {part.type!r}")  # guarded by Message validation


def _image_block(part: ImagePart) -> dict[str, Any]:
    if part.url is not None:
        if part.url.startswith("s3://"):
            fmt = _format_from_name(part.url)
            return {"format": fmt, "source": {"s3Location": {"uri": part.url}}}
        # Converse accepts only inline bytes or S3 objects. Fetching arbitrary URLs server-side
        # would be an SSRF risk, so the caller must send the image data.
        raise CapabilityNotSupportedError(
            "Bedrock does not accept image URLs; send the image as base64 data or an s3:// URI",
            provider=PROVIDER.value,
        )
    assert part.media_type is not None  # guaranteed by ImagePart validation
    try:
        data = part.data_bytes()
    except ValueError as exc:
        raise InvalidRequestError("Image data is not valid base64") from exc
    return {"format": _IMAGE_FORMATS[part.media_type], "source": {"bytes": data}}


def _format_from_name(uri: str) -> str:
    ext = uri.rsplit(".", 1)[-1].lower()
    fmt = {"jpg": "jpeg"}.get(ext, ext)
    if fmt not in _IMAGE_FORMATS.values():
        raise InvalidRequestError(
            "Cannot infer the image format from the S3 URI; use a .png, .jpg, .gif or .webp key"
        )
    return fmt


def _assistant_blocks(message: Message, tools_declared: bool) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in message.parts:
        if isinstance(part, TextPart) and part.text:
            blocks.append({"text": part.text})
        elif isinstance(part, ToolCallPart) and not tools_declared:
            args = part.raw_arguments or json.dumps(part.arguments, ensure_ascii=False)
            blocks.append({"text": f"[Called tool {part.name} (id {part.id}) with {args}]"})
        elif isinstance(part, ToolCallPart):
            # Converse needs a JSON object. Unparseable arguments (raw_arguments) are sent as {}:
            # the tool result that follows already tells the model what went wrong.
            blocks.append(
                {"toolUse": {"toolUseId": part.id, "name": part.name, "input": part.arguments}}
            )
    return blocks


def _result_as_text(part: ToolResultPart) -> str:
    label = "error" if part.is_error else "result"
    return f"[Tool {part.name} (id {part.tool_call_id}) {label}: {part.content}]"


def _tool_result_block(part: ToolResultPart) -> dict[str, Any]:
    # ``status`` is not sent: Bedrock documents it as supported only by some model families.
    # Errors are conveyed in the content text, which every model understands.
    return {"toolResult": {"toolUseId": part.tool_call_id, "content": [{"text": part.content}]}}


# --- response -------------------------------------------------------------------------------


def finish_reason(stop_reason: str | None) -> FinishReason:
    if stop_reason in _MALFORMED:
        raise ModelOutputError(
            f"Model produced malformed output ({stop_reason})", provider=PROVIDER.value
        )
    return _STOP_REASONS.get(stop_reason or "", FinishReason.OTHER)


def usage_from(raw: dict[str, Any] | None) -> Usage | None:
    if not raw:
        return None
    return Usage(
        input_tokens=raw["inputTokens"],
        output_tokens=raw["outputTokens"],
        total_tokens=raw["totalTokens"],
        cached_input_tokens=raw.get("cacheReadInputTokens"),
    )


def message_from_output(content: list[dict[str, Any]]) -> Message:
    parts: list[Part] = []
    for block in content:
        if "text" in block:
            parts.append(TextPart(text=block["text"]))
        elif "toolUse" in block:
            use = block["toolUse"]
            args = use.get("input")
            if isinstance(args, dict):
                parts.append(ToolCallPart(id=use["toolUseId"], name=use["name"], arguments=args))
            else:
                parts.append(
                    ToolCallPart(
                        id=use["toolUseId"], name=use["name"], raw_arguments=json.dumps(args)
                    )
                )
        # reasoningContent, citationsContent, etc. are not part of the neutral model.
    if not parts:
        parts.append(TextPart(text=""))
    return Message(role=Role.ASSISTANT, parts=parts)


def result_from_response(response: dict[str, Any], model: str) -> GenerationResult:
    message = message_from_output(response["output"]["message"]["content"])
    reason = finish_reason(response.get("stopReason"))
    if message.tool_calls:
        reason = FinishReason.TOOL_CALLS
    return GenerationResult(
        provider=PROVIDER,
        model=model,  # Converse does not echo the model id
        message=message,
        finish_reason=reason,
        usage=usage_from(response.get("usage")),
        response_id=response.get("ResponseMetadata", {}).get("RequestId"),
    )


# --- streaming ------------------------------------------------------------------------------


async def map_stream(
    events: AsyncIterator[dict[str, Any]], model: str, request_id: str | None
) -> AsyncIterator[StreamEvent]:
    """Translate ConverseStream events into neutral events.

    Tool-use input arrives as string fragments; a ``ToolCallEvent`` is emitted once the block
    stops. ``metadata`` (usage) follows ``messageStop``, so ``StreamEnd`` is emitted after the
    service closes the stream.
    """
    tools: dict[int, dict[str, Any]] = {}
    stop_reason: str | None = None
    usage: Usage | None = None
    saw_tool_call = False
    async for event in events:
        if "contentBlockStart" in event:
            start = event["contentBlockStart"]
            use = start["start"].get("toolUse")
            if use is not None:
                tools[start["contentBlockIndex"]] = {
                    "id": use["toolUseId"],
                    "name": use["name"],
                    "input": "",
                }
        elif "contentBlockDelta" in event:
            block = event["contentBlockDelta"]
            delta = block["delta"]
            if delta.get("text"):
                yield TextDelta(text=delta["text"])
            elif "toolUse" in delta:
                tools[block["contentBlockIndex"]]["input"] += delta["toolUse"].get("input", "")
        elif "contentBlockStop" in event:
            tool = tools.pop(event["contentBlockStop"]["contentBlockIndex"], None)
            if tool is not None:
                saw_tool_call = True
                yield ToolCallEvent(
                    call=ToolCallPart.from_json(tool["id"], tool["name"], tool["input"])
                )
        elif "messageStop" in event:
            stop_reason = event["messageStop"]["stopReason"]
        elif "metadata" in event:
            usage = usage_from(event["metadata"].get("usage"))
    if stop_reason is None:
        raise ProviderError("Stream ended before the response completed")
    reason = finish_reason(stop_reason)
    yield StreamEnd(
        provider=PROVIDER,
        model=model,
        finish_reason=FinishReason.TOOL_CALLS if saw_tool_call else reason,
        usage=usage,
        response_id=request_id,
    )
