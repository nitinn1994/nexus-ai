from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text

from app.core.exceptions import DatabaseUnavailableError
from app.db.engine import Database
from app.repositories.conversations import ConversationRepository
from app.repositories.sql_conversations import SqlConversationRepository
from tests.repository.contract import RepositoryContract, new_conversation, user

pytestmark = pytest.mark.integration


class TestSqlRepository(RepositoryContract):
    @pytest.fixture
    def repo(self, database: Database) -> ConversationRepository:
        return SqlConversationRepository(database.sessions)


async def test_parts_are_stored_as_jsonb(database: Database) -> None:
    repo = SqlConversationRepository(database.sessions)
    conv, _ = await repo.create(new_conversation(), [user("hello")])
    async with database.engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT jsonb_typeof(parts), parts->0->>'type', parts->0->>'text' "
                    "FROM messages WHERE conversation_id = :id"
                ),
                {"id": conv.id},
            )
        ).one()
    assert tuple(row) == ("array", "text", "hello")


async def test_unreachable_database_is_503() -> None:
    # Port 9 (discard) on localhost: connection refused immediately.
    db = Database("postgresql://nobody@127.0.0.1:9/none")
    try:
        with pytest.raises(DatabaseUnavailableError):
            await SqlConversationRepository(db.sessions).get(uuid.uuid4())
    finally:
        await db.aclose()


async def test_missing_schema_is_503(database_url: str) -> None:
    """Migrations not run: a clear 503 instead of a raw SQL error."""
    admin = Database(database_url)
    async with admin.engine.begin() as conn:
        await conn.execute(text("CREATE SCHEMA IF NOT EXISTS nexus_empty"))
    sep = "&" if "?" in database_url else "?"
    empty = Database(f"{database_url}{sep}options=-csearch_path%3Dnexus_empty")
    try:
        with pytest.raises(DatabaseUnavailableError, match="not initialized"):
            await SqlConversationRepository(empty.sessions).get(uuid.uuid4())
    finally:
        await empty.aclose()
        async with admin.engine.begin() as conn:
            await conn.execute(text("DROP SCHEMA nexus_empty"))
        await admin.aclose()
