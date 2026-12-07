"""ConversationRepository contract: run against every implementation.

Used by tests/unit/test_memory_repository.py (fake) and
tests/integration/test_sql_repository.py (PostgreSQL).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable

import pytest

from app.core.config import ProviderName
from app.core.exceptions import NotFoundError
from app.providers.types import (
    FinishReason,
    ImagePart,
    Message,
    Role,
    TextPart,
    ToolCallPart,
    ToolResultPart,
    Usage,
)
from app.repositories.conversations import (
    ConversationRepository,
    NewConversation,
    NewMessage,
)

RepoFactory = Callable[[], Awaitable[ConversationRepository]]


def new_conversation(**kw: object) -> NewConversation:
    fields: dict[str, object] = {"id": uuid.uuid4(), "provider": ProviderName.OPENAI}
    fields.update(kw)
    return NewConversation.model_validate(fields)


def user(text: str) -> NewMessage:
    return NewMessage(message=Message.user(text))


def assistant(text: str) -> NewMessage:
    return NewMessage(
        message=Message.assistant(text),
        provider=ProviderName.VERTEX,
        model="m-1",
        finish_reason=FinishReason.STOP,
        usage=Usage(input_tokens=10, output_tokens=4, total_tokens=14, cached_input_tokens=2),
    )


class RepositoryContract:
    """Subclasses provide a ``repo`` fixture returning a fresh, empty repository."""

    async def test_create_and_get(self, repo: ConversationRepository) -> None:
        new = new_conversation(title="Trip", system_prompt="Be brief", model="gpt-x")
        conv, stored = await repo.create(new, [user("hi"), assistant("hello")])
        assert conv.id == new.id and conv.title == "Trip" and conv.system_prompt == "Be brief"
        assert conv.provider == ProviderName.OPENAI and conv.model == "gpt-x"
        assert conv.created_at.tzinfo is not None
        assert [m.seq for m in stored] == [0, 1]
        assert stored[0].id != stored[1].id
        assert await repo.get(new.id) == conv
        assert await repo.get(uuid.uuid4()) is None

    async def test_message_round_trip_keeps_all_fields(self, repo: ConversationRepository) -> None:
        call = ToolCallPart(
            id="c1",
            name="lookup",
            arguments={"sku": "A-1", "n": [1, 2]},
            provider_data={"vertex.thought_signature": "c2lnbmF0dXJl"},
        )
        messages = [
            NewMessage(
                message=Message(
                    role=Role.USER,
                    parts=[
                        TextPart(text="what is this? ünïcode ✓"),
                        ImagePart(url="gs://bucket/a.png"),
                        ImagePart(data_base64="aGVsbG8=", media_type="image/png"),
                    ],
                )
            ),
            NewMessage(
                message=Message(role=Role.ASSISTANT, parts=[TextPart(text="Let me check"), call]),
                provider=ProviderName.VERTEX,
                model="gemini-x",
                finish_reason=FinishReason.TOOL_CALLS,
                usage=Usage(input_tokens=5, output_tokens=7, total_tokens=12),
            ),
            NewMessage(
                message=Message(
                    role=Role.TOOL,
                    parts=[ToolResultPart(tool_call_id="c1", name="lookup", content="{}")],
                )
            ),
        ]
        conv, _ = await repo.create(new_conversation(), messages)
        loaded = await repo.list_messages(conv.id, limit=10)
        assert [m.message for m in loaded] == [m.message for m in messages]
        assert loaded[1].message.tool_calls[0].provider_data == call.provider_data
        assert loaded[1].usage == Usage(input_tokens=5, output_tokens=7, total_tokens=12)
        assert loaded[1].finish_reason == FinishReason.TOOL_CALLS
        assert loaded[1].provider == ProviderName.VERTEX and loaded[1].model == "gemini-x"
        assert loaded[0].usage is None and loaded[0].provider is None

    async def test_append_continues_sequence_and_touches_conversation(
        self, repo: ConversationRepository
    ) -> None:
        conv, _ = await repo.create(new_conversation(), [user("1"), assistant("2")])
        stored = await repo.append(conv.id, [user("3"), assistant("4")])
        assert [m.seq for m in stored] == [2, 3]
        assert stored[1].usage is not None and stored[1].usage.cached_input_tokens == 2
        texts = [m.message.text for m in await repo.list_messages(conv.id, limit=10)]
        assert texts == ["1", "2", "3", "4"]
        after = await repo.get(conv.id)
        assert after is not None and after.updated_at >= conv.updated_at

    async def test_append_to_missing_conversation_is_not_found(
        self, repo: ConversationRepository
    ) -> None:
        with pytest.raises(NotFoundError):
            await repo.append(uuid.uuid4(), [user("x")])

    async def test_list_messages_window_and_cursor(self, repo: ConversationRepository) -> None:
        conv, _ = await repo.create(new_conversation(), [user(str(i)) for i in range(7)])
        latest = await repo.list_messages(conv.id, limit=3)
        assert [m.message.text for m in latest] == ["4", "5", "6"]
        earlier = await repo.list_messages(conv.id, limit=3, before_seq=latest[0].seq)
        assert [m.message.text for m in earlier] == ["1", "2", "3"]
        first = await repo.list_messages(conv.id, limit=3, before_seq=earlier[0].seq)
        assert [m.message.text for m in first] == ["0"]
        assert await repo.list_messages(uuid.uuid4(), limit=3) == []

    async def test_concurrent_appends_get_distinct_ordered_seqs(
        self, repo: ConversationRepository
    ) -> None:
        conv, _ = await repo.create(new_conversation(), [user("start")])
        batches = await asyncio.gather(
            *(repo.append(conv.id, [user(f"u{i}"), assistant(f"a{i}")]) for i in range(8))
        )
        for batch in batches:  # each turn's two messages stay adjacent
            assert batch[1].seq == batch[0].seq + 1
        seqs = [m.seq for m in await repo.list_messages(conv.id, limit=100)]
        assert seqs == list(range(17))

    async def test_delete_removes_conversation_and_messages(
        self, repo: ConversationRepository
    ) -> None:
        conv, _ = await repo.create(new_conversation(), [user("hi")])
        assert await repo.delete(conv.id) is True
        assert await repo.get(conv.id) is None
        assert await repo.list_messages(conv.id, limit=10) == []
        assert await repo.delete(conv.id) is False
