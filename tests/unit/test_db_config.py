from __future__ import annotations

import pytest

from app.core.exceptions import ConfigurationError
from app.db import migrate
from app.db.engine import normalize_database_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://u:p@h:5432/db", "postgresql+psycopg://u:p@h:5432/db"),
        ("postgres://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql+psycopg://u:p@h/db", "postgresql+psycopg://u:p@h/db"),
        ("postgresql://u:p%40ss@h/db?sslmode=require", None),
    ],
)
def test_normalize_database_url(url: str, expected: str | None) -> None:
    result = normalize_database_url(url)
    assert result.startswith("postgresql+psycopg://")
    if expected:
        assert result == expected
    else:  # escaped password and query parameters survive
        assert "p%40ss@h/db" in result and "sslmode=require" in result


@pytest.mark.parametrize(
    "url", ["postgresql+asyncpg://u@h/db", "postgresql+psycopg2://u@h/db", "sqlite:///x.db"]
)
def test_other_drivers_are_rejected(url: str) -> None:
    with pytest.raises(ConfigurationError, match="psycopg"):
        normalize_database_url(url)


def test_invalid_url_message_does_not_echo_the_url() -> None:
    with pytest.raises(ConfigurationError) as info:
        normalize_database_url("not a url with secret-password")
    assert "secret-password" not in info.value.message


def test_migrate_cli_without_database_url(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: object
) -> None:
    monkeypatch.chdir(str(tmp_path))  # no .env here
    assert migrate.main([]) == 2
    assert "DATABASE_URL is not set" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["sideways"], ["downgrade"], ["upgrade", "a", "b"]])
def test_migrate_cli_usage(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert migrate.main(argv) == 2
    assert "usage" in capsys.readouterr().err


def test_migration_scripts_have_a_single_head() -> None:
    from alembic.script import ScriptDirectory

    heads = ScriptDirectory.from_config(migrate.alembic_config()).get_heads()
    assert heads == ["0003"]
