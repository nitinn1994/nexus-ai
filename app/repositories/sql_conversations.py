"""PostgreSQL implementation of ConversationRepository."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from pydantic import TypeAdapter
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, ProgrammingError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import ProviderName
from app.core.exceptions import DatabaseUnavailableError, NotFoundError
from app.core.logging import get_logger
from app.db.models import ConversationRow, MessageRow
from app.providers.types import FinishReason, Message, Part, Role, Usage
from app.repositories.conversations import (
    Conversation,
    NewConversation,
    NewMessage,
    StoredMessage,
)

log = get_logger(__name__)
_PARTS = TypeAdapter(list[Part])


class SqlConversationRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[AsyncSession]:
        """A session whose transaction commits on success; DB outages become 503 errors."""
        try:
            async with self._sessions() as session, session.begin():
                yield session
        except (OperationalError, InterfaceError, PoolTimeoutError) as exc:
            log.warning("database_unavailable", error_type=type(exc).__name__)
            raise DatabaseUnavailableError("The database is unavailable") from None
        except ProgrammingError as exc:
            if _sqlstate(exc) == "42P01":  # undefined_table: migrations were not run
                log.error("database_schema_missing", hint="run: python -m app.db.migrate")
                raise DatabaseUnavailableError("The database schema is not initialized") from None
            raise

    async def create(
        self, conversation: NewConversation, messages: Sequence[NewMessage]
    ) -> tuple[Conversation, list[StoredMessage]]:
        async with self._session() as session:
            row = ConversationRow(
                id=conversation.id,
                title=conversation.title,
                system_prompt=conversation.system_prompt,
                provider=conversation.provider.value,
                model=conversation.model,
                next_seq=len(messages),
            )
            session.add(row)
            rows = [_message_row(conversation.id, seq, m) for seq, m in enumerate(messages)]
            session.add_all(rows)
            await session.flush()  # ids and timestamps come back via RETURNING (eager_defaults)
            return _conversation(row), [_stored(r) for r in rows]

    async def get(self, conversation_id: uuid.UUID) -> Conversation | None:
        async with self._session() as session:
            row = await session.get(ConversationRow, conversation_id)
            return _conversation(row) if row else None

    async def append(
        self, conversation_id: uuid.UUID, messages: Sequence[NewMessage]
    ) -> list[StoredMessage]:
        async with self._session() as session:
            # One atomic statement reserves the sequence numbers; it row-locks the conversation
            # until commit, so concurrent appends never interleave or collide.
            reserved = await session.execute(
                update(ConversationRow)
                .where(ConversationRow.id == conversation_id)
                .values(
                    next_seq=ConversationRow.next_seq + len(messages),
                    updated_at=func.now(),
                )
                .returning(ConversationRow.next_seq)
            )
            next_seq = reserved.scalar_one_or_none()
            if next_seq is None:
                raise NotFoundError("Conversation not found")
            first = next_seq - len(messages)
            rows = [_message_row(conversation_id, first + i, m) for i, m in enumerate(messages)]
            session.add_all(rows)
            await session.flush()
            return [_stored(r) for r in rows]

    async def list_messages(
        self, conversation_id: uuid.UUID, *, limit: int, before_seq: int | None = None
    ) -> list[StoredMessage]:
        query = select(MessageRow).where(MessageRow.conversation_id == conversation_id)
        if before_seq is not None:
            query = query.where(MessageRow.seq < before_seq)
        query = query.order_by(MessageRow.seq.desc()).limit(limit)
        async with self._session() as session:
            rows = (await session.scalars(query)).all()
        return [_stored(r) for r in reversed(rows)]

    async def delete(self, conversation_id: uuid.UUID) -> bool:
        async with self._session() as session:
            result = await session.execute(
                delete(ConversationRow)
                .where(ConversationRow.id == conversation_id)
                .returning(ConversationRow.id)
            )
            return result.scalar_one_or_none() is not None


def _sqlstate(exc: DBAPIError) -> str | None:
    state: str | None = getattr(exc.orig, "sqlstate", None)
    return state


def _message_row(conversation_id: uuid.UUID, seq: int, new: NewMessage) -> MessageRow:
    usage = new.usage
    return MessageRow(
        conversation_id=conversation_id,
        seq=seq,
        role=new.message.role.value,
        parts=[p.model_dump(mode="json") for p in new.message.parts],
        provider=new.provider.value if new.provider else None,
        model=new.model,
        finish_reason=new.finish_reason.value if new.finish_reason else None,
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        total_tokens=usage.total_tokens if usage else None,
        cached_input_tokens=usage.cached_input_tokens if usage else None,
    )


def _conversation(row: ConversationRow) -> Conversation:
    return Conversation(
        id=row.id,
        title=row.title,
        system_prompt=row.system_prompt,
        provider=ProviderName(row.provider),
        model=row.model,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _stored(row: MessageRow) -> StoredMessage:
    usage: Usage | None = None
    if row.input_tokens is not None:
        usage = Usage(
            input_tokens=row.input_tokens,
            output_tokens=row.output_tokens or 0,
            total_tokens=row.total_tokens or 0,
            cached_input_tokens=row.cached_input_tokens,
        )
    fields: dict[str, Any] = {
        "id": row.id,
        "conversation_id": row.conversation_id,
        "seq": row.seq,
        "created_at": row.created_at,
        "message": Message(role=Role(row.role), parts=_PARTS.validate_python(row.parts)),
        "provider": ProviderName(row.provider) if row.provider else None,
        "model": row.model,
        "finish_reason": FinishReason(row.finish_reason) if row.finish_reason else None,
        "usage": usage,
    }
    return StoredMessage(**fields)
