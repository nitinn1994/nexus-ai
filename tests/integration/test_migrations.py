"""Migration checks. Sync tests: Alembic runs its own event loop (asyncio.run in env.py)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, inspect, pool
from sqlalchemy.ext.asyncio import create_async_engine

from app.db import migrate
from app.db.engine import normalize_database_url
from app.db.models import Base

pytestmark = pytest.mark.integration


def _with_connection[T](url: str, fn: Callable[[Connection], T]) -> T:
    async def run() -> T:
        engine = create_async_engine(normalize_database_url(url), poolclass=pool.NullPool)
        try:
            async with engine.connect() as conn:
                return await conn.run_sync(fn)
        finally:
            await engine.dispose()

    return asyncio.run(run())


def _tables(conn: Connection) -> set[str]:
    return set(inspect(conn).get_table_names())


def test_migrations_match_models(database_url: str) -> None:
    """The migrated schema equals the ORM models: a model change without a migration fails."""

    def diff(conn: Connection) -> list[object]:
        return list(compare_metadata(MigrationContext.configure(conn), Base.metadata))

    assert _with_connection(database_url, diff) == []


def test_downgrade_and_upgrade_round_trip(database_url: str) -> None:
    try:
        migrate.downgrade(database_url, "base")
        assert not {"conversations", "messages"} & _with_connection(database_url, _tables)
    finally:
        migrate.upgrade(database_url)
    assert {"conversations", "messages", "alembic_version"} <= _with_connection(
        database_url, _tables
    )
