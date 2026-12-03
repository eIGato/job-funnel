"""The `db` tier: tests against a real Postgres 18 in a throwaway container.

Everything under `tests/db/` is marked `db`, and `pyproject.toml` deselects that marker by
default, so `uv run pytest` and the pre-push hook stay hermetic and fast. Run this tier with
`uv run pytest -m db` (Docker must be running). It exists for what a fake cannot show: lock
modes, `ON CONFLICT` under concurrent writers, and statements that read their own row.

One container per session, migrated to head with the project's own Alembic scripts, so the
schema under test is the one production gets. Each test starts from empty tables.

The services reach the database through `funnel.db.session_scope`, which builds its engine from
`get_settings().database_url`. The tier points that at the container the way production is
configured — `DATABASE_URL` in the environment — and clears the three cached constructors so
they are built again from it; it patches nothing inside the code under test.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import text

if TYPE_CHECKING:
    from collections.abc import Iterator

_IMAGE = "postgres:18"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    here = Path(__file__).parent
    for item in items:
        if item.path.is_relative_to(here):
            item.add_marker(pytest.mark.db)


def _reset_caches() -> None:
    from funnel.config import get_settings
    from funnel.db import get_engine, get_sessionmaker

    if get_engine.cache_info().currsize:
        get_engine().dispose()
    for cached in (get_sessionmaker, get_engine, get_settings):
        cached.cache_clear()


@pytest.fixture(scope="session")
def database_url() -> Iterator[str]:
    from alembic import command
    from alembic.config import Config
    from testcontainers.community.postgres import PostgresContainer

    with PostgresContainer(_IMAGE, driver="psycopg") as pg, pytest.MonkeyPatch.context() as mp:
        url = pg.get_connection_url()
        mp.setenv("DATABASE_URL", url)
        _reset_caches()
        command.upgrade(Config(Path(__file__).parents[2] / "alembic.ini"), "head")
        yield url
        _reset_caches()


@pytest.fixture(autouse=True)
def empty_tables(database_url: str) -> None:
    """Every table but Alembic's own, emptied and with its sequences restarted."""
    from funnel.db import get_engine

    with get_engine().begin() as conn:
        tables = conn.scalars(
            text(
                "SELECT quote_ident(tablename) FROM pg_tables "
                "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
            )
        ).all()
        conn.execute(text(f"TRUNCATE {', '.join(tables)} RESTART IDENTITY CASCADE"))
