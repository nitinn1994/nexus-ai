"""/api/v1/chat: multi-turn conversations stored in PostgreSQL."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Response, status
from fastapi.sse import EventSourceResponse

from app.api import sse
from app.api.dependencies import ChatServiceDep, ToolRegistryDep
from app.api.errors import ErrorResponse
from app.api.schemas.ai import DeltaEvent, UsageOut
from app.api.schemas.chat import (
    ChatDoneEvent,
    ChatResponse,
    ChatTurnRequest,
    ConversationOut,
    NewChatRequest,
    ToolCallEventOut,
    ToolResultEventOut,
)
from app.providers.types import TextDelta, ToolCallEvent
from app.services.chat import ChatService, PreparedTurn, TurnResult
from app.tools.loop import ToolExecution

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (400, 404, 422, 429, 502, 503, 504)
}


def _responses(json_status: int) -> dict[int | str, dict[str, object]]:
    return {
        json_status: {
            "model": ChatResponse,
            "description": "The stored reply (when `stream` is false)",
        },
        200: {
            "content": {"text/event-stream": {}},
            "description": (
                "When `stream` is true: server-sent events `delta` ({text}), `tool_call` "
                "({id, name, arguments}) and `tool_result` ({tool_call_id, name, is_error, "
                "content, duration_ms}) as they happen, then `done` (conversation_id, "
                "message_id, usage, ...) once the turn is stored, or `error`. A turn "
                "interrupted by an error or a disconnect is not stored."
            ),
        },
        **ERRORS,
    }


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=None,
    responses=_responses(201),
)
async def start_conversation(
    body: NewChatRequest, service: ChatServiceDep, tools: ToolRegistryDep, response: Response
) -> ChatResponse | EventSourceResponse:
    """Start a conversation with its first message and get the reply.

    The conversation is created only if the model answers; a failed first turn stores nothing.
    """
    prepared = service.prepare_new(body.to_conversation(), body.to_turn(tools))
    location = f"{router.prefix}/{prepared.conversation_id}"
    if body.stream:
        return await _stream(service, prepared)
    result = await service.run(prepared)
    response.headers["Location"] = location
    return ChatResponse.of(result)


@router.post(
    "/{conversation_id}/messages",
    status_code=status.HTTP_200_OK,
    response_model=None,
    responses=_responses(200),
)
async def send_message(
    conversation_id: uuid.UUID,
    body: ChatTurnRequest,
    service: ChatServiceDep,
    tools: ToolRegistryDep,
) -> ChatResponse | EventSourceResponse:
    """Send a message in a conversation and get the reply. The trimmed history is included."""
    prepared = await service.prepare_reply(conversation_id, body.to_turn(tools))
    if body.stream:
        return await _stream(service, prepared)
    return ChatResponse.of(await service.run(prepared))


@router.get("/{conversation_id}", response_model=ConversationOut, responses=ERRORS)
async def get_conversation(
    conversation_id: uuid.UUID,
    service: ChatServiceDep,
    limit: Annotated[int, Query(ge=1, le=500, description="Most recent messages")] = 100,
    before: Annotated[int | None, Query(ge=0, description="Only messages with seq < this")] = None,
) -> ConversationOut:
    """A conversation and its most recent messages (oldest first)."""
    conversation = await service.get(conversation_id)
    messages, has_more = await service.messages(conversation_id, limit=limit, before_seq=before)
    return ConversationOut.of(conversation, messages, has_more=has_more)


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, responses=ERRORS)
async def delete_conversation(conversation_id: uuid.UUID, service: ChatServiceDep) -> None:
    """Delete a conversation and all its messages."""
    await service.delete(conversation_id)


async def _stream(service: ChatService, prepared: PreparedTurn) -> EventSourceResponse:
    return await sse.open_stream(
        service.stream(prepared),
        _frame,
        headers={"X-Conversation-Id": str(prepared.conversation_id)},
    )


def _frame(item: TextDelta | ToolCallEvent | ToolExecution | TurnResult) -> bytes:
    if isinstance(item, TextDelta):
        return sse.encode("delta", DeltaEvent(text=item.text))
    if isinstance(item, ToolCallEvent):
        call = item.call
        return sse.encode(
            "tool_call", ToolCallEventOut(id=call.id, name=call.name, arguments=call.arguments)
        )
    if isinstance(item, ToolExecution):
        return sse.encode(
            "tool_result",
            ToolResultEventOut(
                tool_call_id=item.result.tool_call_id,
                name=item.result.name,
                is_error=item.result.is_error,
                content=item.result.content,
                duration_ms=item.duration_ms,
            ),
        )
    m = item.message
    return sse.encode(
        "done",
        ChatDoneEvent(
            conversation_id=item.conversation_id,
            message_id=m.id,
            seq=m.seq,
            provider=m.provider,
            model=m.model,
            finish_reason=m.finish_reason,
            model_calls=item.model_calls,
            usage=UsageOut.of(item.usage),
            response_id=item.response_id,
        ),
    )
