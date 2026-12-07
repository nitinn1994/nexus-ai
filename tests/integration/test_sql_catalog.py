from __future__ import annotations

import pytest
from sqlalchemy import func, select, update

from app.db import seed
from app.db.engine import Database
from app.db.models import InventoryRow, ProductRow
from app.repositories.catalog import CatalogRepository
from app.repositories.sql_catalog import SqlCatalogRepository
from tests.repository.catalog_contract import CatalogContract

pytestmark = pytest.mark.integration


@pytest.fixture
async def seeded(database: Database) -> Database:
    async with database.engine.begin() as conn:
        await seed.seed(conn)
    return database


class TestSqlCatalog(CatalogContract):
    @pytest.fixture
    def catalog(self, seeded: Database) -> CatalogRepository:
        return SqlCatalogRepository(seeded.sessions)


async def test_seed_is_idempotent_and_keeps_changes(seeded: Database) -> None:
    async with seeded.engine.begin() as conn:
        await conn.execute(
            update(InventoryRow)
            .where(InventoryRow.sku == "TENT-2P", InventoryRow.warehouse == "east")
            .values(quantity=99)
        )
        await seed.seed(conn)
        products = (await conn.execute(select(func.count()).select_from(ProductRow))).scalar()
        qty = (
            await conn.execute(
                select(InventoryRow.quantity).where(
                    InventoryRow.sku == "TENT-2P", InventoryRow.warehouse == "east"
                )
            )
        ).scalar()
    assert products == len(seed.PRODUCTS)
    assert qty == 99
