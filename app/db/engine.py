"""Async SQLAlchemy engine for PostgreSQL (psycopg 3 driver)."""

from __future__ import annotations

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.exceptions import ConfigurationError

DRIVER = "postgresql+psycopg"


def normalize_database_url(url: str) -> str:
    """Accept ``postgresql://``/``postgres://`` and use the psycopg 3 driver.

    Other drivers (e.g. psycopg2, asyncpg) are rejected rather than silently swapped, because
    only psycopg 3 is installed (it is shared with the LangGraph checkpointer).
    """
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise ConfigurationError("DATABASE_URL is not a valid database URL") from None
    if parsed.drivername in ("postgresql", "postgres"):
        parsed = parsed.set(drivername=DRIVER)
    if parsed.drivername != DRIVER:
        raise ConfigurationError(
            f"DATABASE_URL must use PostgreSQL with the psycopg driver ('{DRIVER}://...'), "
            f"got '{parsed.drivername}://...'"
        )
    return parsed.render_as_string(hide_password=False)


class Database:
    """Owns the connection pool. Creating it does not connect; connections open on first use."""

    def __init__(self, url: str, *, pool_size: int = 5) -> None:
        self.engine: AsyncEngine = create_async_engine(
            normalize_database_url(url),
            pool_size=pool_size,
            max_overflow=pool_size,
            pool_pre_ping=True,  # drop connections the server closed while idle
            pool_timeout=10,
        )
        self.sessions: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine, expire_on_commit=False
        )

    async def aclose(self) -> None:
        await self.engine.dispose()
