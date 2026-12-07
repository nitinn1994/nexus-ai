"""Conversion between the neutral domain model and google-genai types (Vertex AI mode).

Types verified against google-genai 3.7.0 (``Content``, ``Part``, ``FunctionCall``,
``FunctionResponse``, ``GenerateContentConfig``, ``GenerateContentResponse``).
"""

from __future__ import annotations

import base64
import uuid
from collections.abc import AsyncIterator
from typing import Any

from google.genai import types as gt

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

PROVIDER = ProviderName.VERTEX

# Gemini does not always return function-call ids. The neutral model needs one, so missing ids
# are synthesized with this prefix and never sent back to Vertex.
SYNTHETIC_ID_PREFIX = "vtx_"
THOUGHT_SIGNATURE_KEY = "vertex.thought_signature"

_MIME_BY_EXT = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif",
                "webp": "image/webp"}  # fmt: skip

_FINISH = {
    gt.FinishReason.STOP: FinishReason.STOP,
    gt.FinishReason.MAX_TOKENS: FinishReason.LENGTH,
}
_FILTERED = {
    gt.FinishReason.SAFETY,
    gt.FinishReason.RECITATION,
    gt.FinishReason.BLOCKLIST,
    gt.FinishReason.PROHIBITED_CONTENT,
    gt.FinishReason.SPII,
    gt.FinishReason.IMAGE_SAFETY,
    gt.FinishReason.IMAGE_PROHIBITED_CONTENT,
    gt.FinishReason.IMAGE_RECITATION,
    gt.FinishReason.MODEL_ARMOR,
}
_MALFORMED = {
    gt.FinishReason.MALFORMED_FUNCTION_CALL,
    gt.FinishReason.UNEXPECTED_TOOL_CALL,
    gt.FinishReason.MALFORMED_RESPONSE,
    gt.FinishReason.MISSING_THOUGHT_SIGNATURE,
}


# --- request --------------------------------------------------------------------------------


def build_config(
    request: GenerationRequest, *, json_schema: dict[str, Any] | None = None
) -> gt.GenerateContentConfig:
    system = "\n\n".join(m.text for m in request.messages if m.role is Role.SYSTEM and m.text)
    config = gt.GenerateContentConfig(
        system_instruction=system or None,
        temperature=request.temperature,
        max_output_tokens=request.max_output_tokens,
        # The application executes tools itself (ADR-0003). AFC only runs for Python callables,
        # which are never passed, but it is disabled explicitly so that can never change.
        automatic_function_calling=gt.AutomaticFunctionCallingConfig(disable=True),
    )
    if request.tools:
        config.tools = [
            gt.Tool(
                function_declarations=[
                    gt.FunctionDeclaration(
                        name=t.name, description=t.description, parameters_json_schema=t.parameters
                    )
                    for t in request.tools
                ]
            )
        ]
        if request.tool_choice is not None:
            config.tool_config = gt.ToolConfig(function_calling_config=_calling_config(request))
    if json_schema is not None:
        config.response_mime_type = "application/json"
        config.response_json_schema = json_schema
    return config


def _calling_config(request: GenerationRequest) -> gt.FunctionCallingConfig:
    choice = request.tool_choice
    if isinstance(choice, NamedToolChoice):
        return gt.FunctionCallingConfig(
            mode=gt.FunctionCallingConfigMode.ANY, allowed_function_names=[choice.name]
        )
    mode = {
        "auto": gt.FunctionCallingConfigMode.AUTO,
        "required": gt.FunctionCallingConfigMode.ANY,
        "none": gt.FunctionCallingConfigMode.NONE,
    }[str(choice)]
    return gt.FunctionCallingConfig(mode=mode)


def to_contents(messages: list[Message]) -> list[gt.Content]:
    """Conversation turns (system messages go to ``system_instruction``).

    Tool results are sent as a ``user`` turn. Consecutive messages with the same Gemini role are
    merged, so the responses to parallel function calls land in a single turn as required.
    """
    out: list[gt.Content] = []
    for message in messages:
        match message.role:
            case Role.SYSTEM:
                continue
            case Role.USER:
                role, parts = "user", [_user_part(p) for p in message.parts]
            case Role.ASSISTANT:
                role, parts = "model", _model_parts(message)
            case Role.TOOL:
                role = "user"
                parts = [_tool_result(p) for p in message.parts if isinstance(p, ToolResultPart)]
        if not parts:
            continue
        if out and out[-1].role == role:
            assert out[-1].parts is not None
            out[-1].parts.extend(parts)
        else:
            out.append(gt.Content(role=role, parts=parts))
    return out


def _user_part(part: Part) -> gt.Part:
    if isinstance(part, TextPart):
        return gt.Part(text=part.text)
    if isinstance(part, ImagePart):
        return _image_part(part)
    raise ValueError(f"Unsupported user part {part.type!r}")  # guarded by Message validation


def _image_part(part: ImagePart) -> gt.Part:
    if part.url is not None:
        if not part.url.startswith("gs://"):
            # Only Cloud Storage URIs are passed by reference; the server never fetches URLs.
            raise CapabilityNotSupportedError(
                "Vertex AI image input accepts base64 data or gs:// URIs, not http(s) URLs",
                provider=PROVIDER.value,
            )
        mime = part.media_type or _MIME_BY_EXT.get(part.url.rsplit(".", 1)[-1].lower())
        if mime is None:
            raise InvalidRequestError(
                "Cannot infer the image type from the gs:// URI; set media_type"
            )
        return gt.Part(file_data=gt.FileData(file_uri=part.url, mime_type=mime))
    try:
        data = part.data_bytes()
    except ValueError as exc:
        raise InvalidRequestError("Image data is not valid base64") from exc
    return gt.Part(inline_data=gt.Blob(data=data, mime_type=part.media_type))


def _native_id(call_id: str) -> str | None:
    return None if call_id.startswith(SYNTHETIC_ID_PREFIX) else call_id


def _model_parts(message: Message) -> list[gt.Part]:
    parts: list[gt.Part] = []
    for part in message.parts:
        if isinstance(part, TextPart) and part.text:
            parts.append(gt.Part(text=part.text))
        elif isinstance(part, ToolCallPart):
            signature = part.provider_data.get(THOUGHT_SIGNATURE_KEY)
            parts.append(
                gt.Part(
                    function_call=gt.FunctionCall(
                        id=_native_id(part.id), name=part.name, args=part.arguments
                    ),
                    thought_signature=base64.b64decode(signature) if signature else None,
                )
            )
    return parts


def _tool_result(part: ToolResultPart) -> gt.Part:
    # Gemini documents "output" / "error" as the keys of a function response.
    key = "error" if part.is_error else "output"
    return gt.Part(
        function_response=gt.FunctionResponse(
            id=_native_id(part.tool_call_id), name=part.name, response={key: part.content}
        )
    )


# --- response -------------------------------------------------------------------------------


def tool_call_from(part: gt.Part) -> ToolCallPart:
    call = part.function_call
    assert call is not None
    data = {}
    if part.thought_signature:
        data[THOUGHT_SIGNATURE_KEY] = base64.b64encode(part.thought_signature).decode()
    return ToolCallPart(
        id=call.id or f"{SYNTHETIC_ID_PREFIX}{uuid.uuid4().hex[:16]}",
        name=call.name or "",
        arguments=dict(call.args or {}),
        provider_data=data,
    )


def _candidate(response: gt.GenerateContentResponse) -> gt.Candidate | None:
    return response.candidates[0] if response.candidates else None


def _prompt_blocked(response: gt.GenerateContentResponse) -> bool:
    feedback = response.prompt_feedback
    return feedback is not None and feedback.block_reason is not None


def finish_reason(reason: gt.FinishReason | None) -> FinishReason:
    if reason in _MALFORMED:
        assert reason is not None
        raise ModelOutputError(
            f"Model produced malformed output ({reason.value})", provider=PROVIDER.value
        )
    if reason in _FILTERED:
        return FinishReason.CONTENT_FILTER
    return _FINISH.get(reason, FinishReason.OTHER) if reason is not None else FinishReason.OTHER


def usage_from(meta: gt.GenerateContentResponseUsageMetadata | None) -> Usage | None:
    if meta is None or meta.prompt_token_count is None:
        return None
    # Thinking tokens are billed as output, so they are counted as output tokens.
    output = (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)
    return Usage(
        input_tokens=meta.prompt_token_count,
        output_tokens=output,
        total_tokens=meta.total_token_count or meta.prompt_token_count + output,
        cached_input_tokens=meta.cached_content_token_count,
    )


def message_from_parts(parts: list[gt.Part]) -> Message:
    out: list[Part] = []
    for part in parts:
        if part.function_call is not None:
            out.append(tool_call_from(part))
        elif part.text and not part.thought:
            out.append(TextPart(text=part.text))
        # Thought summaries, code execution and other parts are not part of the neutral model.
    return Message(role=Role.ASSISTANT, parts=out or [TextPart(text="")])


def result_from_response(response: gt.GenerateContentResponse, model: str) -> GenerationResult:
    candidate = _candidate(response)
    if candidate is None:
        if not _prompt_blocked(response):
            raise ProviderError("Vertex AI returned no candidates", provider=PROVIDER.value)
        message = Message(role=Role.ASSISTANT, parts=[TextPart(text="")])
        reason = FinishReason.CONTENT_FILTER
    else:
        parts = candidate.content.parts if candidate.content and candidate.content.parts else []
        message = message_from_parts(parts)
        reason = finish_reason(candidate.finish_reason)
        if message.tool_calls:
            reason = FinishReason.TOOL_CALLS
    return GenerationResult(
        provider=PROVIDER,
        model=response.model_version or model,
        message=message,
        finish_reason=reason,
        usage=usage_from(response.usage_metadata),
        response_id=response.response_id,
    )


# --- streaming ------------------------------------------------------------------------------


async def map_stream(
    chunks: AsyncIterator[gt.GenerateContentResponse], model: str
) -> AsyncIterator[StreamEvent]:
    """Translate streamed ``GenerateContentResponse`` chunks into neutral events.

    Gemini streams each function call as one complete part, so no argument assembly is needed.
    """
    reason: FinishReason | None = None
    usage: Usage | None = None
    saw_tool_call = False
    model_version: str | None = None
    response_id: str | None = None
    async for chunk in chunks:
        model_version = chunk.model_version or model_version
        response_id = chunk.response_id or response_id
        usage = usage_from(chunk.usage_metadata) or usage
        candidate = _candidate(chunk)
        if candidate is None:
            if _prompt_blocked(chunk):
                reason = FinishReason.CONTENT_FILTER
            continue
        for part in (
            candidate.content.parts if candidate.content and candidate.content.parts else []
        ):
            if part.function_call is not None:
                saw_tool_call = True
                yield ToolCallEvent(call=tool_call_from(part))
            elif part.text and not part.thought:
                yield TextDelta(text=part.text)
        if candidate.finish_reason is not None:
            reason = finish_reason(candidate.finish_reason)
    if reason is None:
        raise ProviderError("Stream ended before the response completed")
    yield StreamEnd(
        provider=PROVIDER,
        model=model_version or model,
        finish_reason=FinishReason.TOOL_CALLS if saw_tool_call else reason,
        usage=usage,
        response_id=response_id,
    )
