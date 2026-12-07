"""In-memory ConversationRepository for service/API tests.

The same repository contract suite runs against this fake and against PostgreSQL
(tests/integration), so the fake cannot drift from the real behavior.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from app.core.exceptions import NotFoundError
from app.providers.types import Message
from app.repositories.conversations import (
    Conversation,
    NewConversation,
    NewMessage,
    StoredMessage,
)


class MemoryConversationRepository:
    def __init__(self) -> None:
        self.conversations: dict[uuid.UUID, Conversation] = {}
        self.messages: dict[uuid.UUID, list[StoredMessage]] = {}
        self._next_id = 1
        self.fail_with: Exception | None = None  # raise from every call (outage simulation)

    def _check(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def _store(self, conversation_id: uuid.UUID, seq: int, new: NewMessage) -> StoredMessage:
        stored = StoredMessage(
            **new.model_dump(exclude={"message"}),
            # Round-trip through JSON like the JSONB column, so provider_data etc. must survive.
            message=Message.model_validate(new.message.model_dump(mode="json")),
            id=self._next_id,
            conversation_id=conversation_id,
            seq=seq,
            created_at=datetime.now(UTC),
        )
        self._next_id += 1
        return stored

    async def create(
        self, conversation: NewConversation, messages: Sequence[NewMessage]
    ) -> tuple[Conversation, list[StoredMessage]]:
        self._check()
        if conversation.id in self.conversations:
            raise ValueError("duplicate conversation id")
        now = datetime.now(UTC)
        conv = Conversation(**conversation.model_dump(), created_at=now, updated_at=now)
        stored = [self._store(conv.id, i, m) for i, m in enumerate(messages)]
        self.conversations[conv.id] = conv
        self.messages[conv.id] = stored
        return conv, stored

    async def get(self, conversation_id: uuid.UUID) -> Conversation | None:
        self._check()
        return self.conversations.get(conversation_id)

    async def append(
        self, conversation_id: uuid.UUID, messages: Sequence[NewMessage]
    ) -> list[StoredMessage]:
        self._check()
        conv = self.conversations.get(conversation_id)
        if conv is None:
            raise NotFoundError("Conversation not found")
        existing = self.messages[conversation_id]
        start = existing[-1].seq + 1 if existing else 0
        stored = [self._store(conversation_id, start + i, m) for i, m in enumerate(messages)]
        existing.extend(stored)
        self.conversations[conversation_id] = conv.model_copy(
            update={"updated_at": datetime.now(UTC)}
        )
        return stored

    async def list_messages(
        self, conversation_id: uuid.UUID, *, limit: int, before_seq: int | None = None
    ) -> list[StoredMessage]:
        self._check()
        items = [
            m
            for m in self.messages.get(conversation_id, [])
            if before_seq is None or m.seq < before_seq
        ]
        return items[-limit:] if limit > 0 else []

    async def delete(self, conversation_id: uuid.UUID) -> bool:
        self._check()
        self.messages.pop(conversation_id, None)
        return self.conversations.pop(conversation_id, None) is not None
