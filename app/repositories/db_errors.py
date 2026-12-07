"""Translate database failures into application errors (shared by the SQL repositories)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, ProgrammingError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from app.core.exceptions import DatabaseUnavailableError
from app.core.logging import get_logger

log = get_logger(__name__)


@asynccontextmanager
async def translate_db_errors() -> AsyncIterator[None]:
    """Outages and a missing schema become 503 ``database_unavailable``; other errors pass."""
    try:
        yield
    except (OperationalError, InterfaceError, PoolTimeoutError) as exc:
        log.warning("database_unavailable", error_type=type(exc).__name__)
        raise DatabaseUnavailableError("The database is unavailable") from None
    except ProgrammingError as exc:
        if _sqlstate(exc) == "42P01":  # undefined_table: migrations were not run
            log.error("database_schema_missing", hint="run: python -m app.db.migrate")
            raise DatabaseUnavailableError("The database schema is not initialized") from None
        raise


def _sqlstate(exc: DBAPIError) -> str | None:
    state: str | None = getattr(exc.orig, "sqlstate", None)
    return state
