"""Run database migrations.

    uv run python -m app.db.migrate                    # upgrade to the latest revision
    uv run python -m app.db.migrate downgrade <rev>    # e.g. "base" removes all tables

Configuration is built in code, so it also works from the installed package in the Docker
image. For authoring migrations use the alembic CLI (configured in pyproject.toml):
``uv run alembic revision --autogenerate -m "..."``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError
from app.db.engine import normalize_database_url

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class _DatabaseEnv(BaseSettings):
    # Only DATABASE_URL: migrations must not require AI provider configuration.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: SecretStr | None = None


def database_url_from_env() -> str:
    url = _DatabaseEnv().database_url
    if url is None:
        raise ConfigurationError("DATABASE_URL is not set")
    return normalize_database_url(url.get_secret_value())


def alembic_config(database_url: str | None = None) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    if database_url is not None:
        # Passed as an attribute, not an ini option, so '%' in passwords needs no escaping.
        cfg.attributes["database_url"] = normalize_database_url(database_url)
    return cfg


def upgrade(database_url: str | None = None, revision: str = "head") -> None:
    command.upgrade(alembic_config(database_url), revision)


def downgrade(database_url: str | None = None, revision: str = "base") -> None:
    command.downgrade(alembic_config(database_url), revision)


USAGE = "usage: python -m app.db.migrate [upgrade [REVISION] | downgrade REVISION]"


def main(argv: list[str]) -> int:
    action, *rest = argv or ["upgrade"]
    if (
        action not in ("upgrade", "downgrade")
        or len(rest) > 1
        or (action == "downgrade" and not rest)
    ):
        print(USAGE, file=sys.stderr)
        return 2
    try:
        url = database_url_from_env()
    except ConfigurationError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return 2
    revision = rest[0] if rest else "head"
    if action == "upgrade":
        upgrade(url, revision)
    else:
        downgrade(url, revision)
    print(f"migrations: {action} to {revision} complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
