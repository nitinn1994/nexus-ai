"""CatalogRepository contract over the demo seed data (fake and PostgreSQL)."""

from __future__ import annotations

from decimal import Decimal

from app.repositories.catalog import CatalogRepository


class CatalogContract:
    """Subclasses provide a ``catalog`` fixture holding the seed data."""

    async def test_search_matches_every_word(self, catalog: CatalogRepository) -> None:
        found = await catalog.search_products("down sleeping")
        assert [p.sku for p in found] == ["BAG-0C"]
        assert found[0].price == Decimal("249.50") and found[0].currency == "USD"

    async def test_search_is_case_insensitive_and_matches_category(
        self, catalog: CatalogRepository
    ) -> None:
        assert [p.sku for p in await catalog.search_products("TENT")] == ["TENT-4P", "TENT-2P"]
        assert {p.sku for p in await catalog.search_products("cooking")} == {
            "STOVE-CAN",
            "POT-TI",
        }

    async def test_search_filters_and_limit(self, catalog: CatalogRepository) -> None:
        cheap = await catalog.search_products("bag", max_price=Decimal("100"))
        assert [p.sku for p in cheap] == ["BAG-10C"]
        assert await catalog.search_products("tent", category="sleeping") == []
        assert len(await catalog.search_products("e", limit=3)) == 3

    async def test_search_treats_like_wildcards_literally(self, catalog: CatalogRepository) -> None:
        assert await catalog.search_products("%") == []
        assert await catalog.search_products("_") == []

    async def test_get_products(self, catalog: CatalogRepository) -> None:
        found = await catalog.get_products(["TENT-2P", "NOPE", "LAMP-HD"])
        assert set(found) == {"TENT-2P", "LAMP-HD"}
        assert await catalog.get_products([]) == {}

    async def test_stock(self, catalog: CatalogRepository) -> None:
        levels = await catalog.stock("TENT-2P")
        assert [(s.warehouse, s.quantity) for s in levels] == [("east", 14), ("west", 3)]
        assert await catalog.stock("NOPE") == []

    async def test_order(self, catalog: CatalogRepository) -> None:
        order = await catalog.get_order("ORD-1001")
        assert order is not None
        assert (order.status, order.carrier, order.tracking_number) == (
            "delivered",
            "ParcelCo",
            "PC123456",
        )
        assert [(i.sku, i.quantity, i.unit_price) for i in order.items] == [
            ("PAD-AIR", 2, Decimal("119.00")),
            ("TENT-2P", 1, Decimal("189.00")),
        ]
        assert order.items[1].name == "Trailhead 2-Person Tent"
        assert await catalog.get_order("ORD-9999") is None
