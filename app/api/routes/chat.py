"""/api/v1/chat: multi-turn conversations stored in PostgreSQL."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Response, status
from fastapi.sse import EventSourceResponse

from app.api import sse
from app.api.dependencies import ChatServiceDep
from app.api.errors import ErrorResponse
from app.api.schemas.ai import DeltaEvent, UsageOut
from app.api.schemas.chat import (
    ChatDoneEvent,
    ChatResponse,
    ChatTurnRequest,
    ConversationOut,
    NewChatRequest,
)
from app.providers.types import TextDelta
from app.services.chat import ChatService, PreparedTurn, TurnResult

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
                "When `stream` is true: server-sent events `delta` ({text}) repeated, then "
                "`done` (conversation_id, message_id, usage, ...) once the reply is stored, "
                "or `error`. A reply interrupted by an error or a disconnect is not stored."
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
    body: NewChatRequest, service: ChatServiceDep, response: Response
) -> ChatResponse | EventSourceResponse:
    """Start a conversation with its first message and get the reply.

    The conversation is created only if the model answers; a failed first turn stores nothing.
    """
    prepared = service.prepare_new(body.to_conversation(), body.to_turn())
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
    conversation_id: uuid.UUID, body: ChatTurnRequest, service: ChatServiceDep
) -> ChatResponse | EventSourceResponse:
    """Send a message in a conversation and get the reply. The trimmed history is included."""
    prepared = await service.prepare_reply(conversation_id, body.to_turn())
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


def _frame(item: TextDelta | TurnResult) -> bytes:
    if isinstance(item, TextDelta):
        return sse.encode("delta", DeltaEvent(text=item.text))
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
            usage=UsageOut.of(m.usage),
            response_id=item.response_id,
        ),
    )
