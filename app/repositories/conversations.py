"""Conversation storage port.

Services depend on ``ConversationRepository``; the PostgreSQL implementation lives in
``app/repositories/sql_conversations.py``. Records use the provider-neutral ``Message`` type.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from app.core.config import ProviderName
from app.providers.types import FinishReason, Message, Role, Usage


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class NewConversation(_Record):
    id: uuid.UUID
    title: str | None = None
    system_prompt: str | None = None
    provider: ProviderName
    model: str | None = None  # None: follow the provider's configured default


class Conversation(NewConversation):
    created_at: datetime
    updated_at: datetime


class NewMessage(_Record):
    message: Message
    # Assistant messages only: who produced it, why it stopped, and token usage.
    provider: ProviderName | None = None
    model: str | None = None
    finish_reason: FinishReason | None = None
    usage: Usage | None = None

    def model_post_init(self, __context: object) -> None:
        if self.message.role == Role.SYSTEM:
            raise ValueError("system prompts are stored on the conversation, not as messages")


class StoredMessage(NewMessage):
    id: int
    conversation_id: uuid.UUID
    seq: int
    created_at: datetime


class ConversationRepository(Protocol):
    async def create(
        self, conversation: NewConversation, messages: Sequence[NewMessage]
    ) -> tuple[Conversation, list[StoredMessage]]:
        """Create a conversation with its first messages, atomically."""
        ...

    async def get(self, conversation_id: uuid.UUID) -> Conversation | None: ...

    async def append(
        self, conversation_id: uuid.UUID, messages: Sequence[NewMessage]
    ) -> list[StoredMessage]:
        """Append messages atomically, after any already stored (also under concurrency).

        Raises NotFoundError if the conversation does not exist (e.g. deleted meanwhile).
        """
        ...

    async def list_messages(
        self, conversation_id: uuid.UUID, *, limit: int, before_seq: int | None = None
    ) -> list[StoredMessage]:
        """The latest ``limit`` messages (before ``before_seq`` if given), oldest first."""
        ...

    async def delete(self, conversation_id: uuid.UUID) -> bool:
        """Delete a conversation and its messages. False if it did not exist."""
        ...
