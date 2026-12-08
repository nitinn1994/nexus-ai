"""PostgreSQL integration fixtures.

Point NEXUS_TEST_DATABASE_URL at a disposable database, e.g. from docker compose:

    NEXUS_TEST_DATABASE_URL=postgresql://nexus:nexus@127.0.0.1:5432/nexus \\
        uv run pytest -m integration

The schema is dropped and re-created with the Alembic migrations. Never use a database that
holds data you want to keep.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy import text

from app.db import migrate
from app.db.engine import Database

ENV = "NEXUS_TEST_DATABASE_URL"


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    url = os.environ.get(ENV)
    if not url:
        pytest.skip(f"set {ENV} to run PostgreSQL integration tests")
    migrate.downgrade(url, "base")
    migrate.upgrade(url)
    yield url


@pytest.fixture
async def database(database_url: str) -> AsyncIterator[Database]:
    db = Database(database_url, pool_size=10)
    async with db.engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE conversations, messages, products, inventory, orders, order_items, "
                "documents "
                "RESTART IDENTITY CASCADE"
            )
        )
    yield db
    await db.aclose()
