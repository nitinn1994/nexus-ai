"""In-memory CatalogRepository holding the same demo data as ``app/db/seed.py``.

The catalog contract suite runs against this fake and against seeded PostgreSQL.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal

from app.db import seed
from app.repositories.catalog import Order, OrderLine, Product, StockLevel

NOW = datetime(2026, 12, 1, tzinfo=UTC)


class MemoryCatalogRepository:
    def __init__(self) -> None:
        self.products = {p["sku"]: Product(currency="USD", **p) for p in seed.PRODUCTS}
        self.inventory = [dict(i) for i in seed.INVENTORY]
        self.orders = {o["id"]: dict(o) for o in seed.ORDERS}
        self.items = [dict(i) for i in seed.ORDER_ITEMS]

    async def search_products(
        self,
        query: str,
        *,
        category: str | None = None,
        max_price: Decimal | None = None,
        limit: int = 5,
    ) -> list[Product]:
        words = [w.lower() for w in query.split()]
        found = [
            p
            for p in self.products.values()
            if all(w in f"{p.name} {p.description} {p.category}".lower() for w in words)
            and (category is None or p.category.lower() == category.lower())
            and (max_price is None or p.price <= max_price)
        ]
        return sorted(found, key=lambda p: p.name)[:limit]

    async def get_products(self, skus: Sequence[str]) -> dict[str, Product]:
        return {s: self.products[s] for s in skus if s in self.products}

    async def stock(self, sku: str) -> list[StockLevel]:
        rows = sorted((i for i in self.inventory if i["sku"] == sku), key=lambda i: i["warehouse"])
        return [StockLevel(warehouse=i["warehouse"], quantity=i["quantity"]) for i in rows]

    async def get_order(self, order_id: str) -> Order | None:
        order = self.orders.get(order_id)
        if order is None:
            return None
        lines = sorted((i for i in self.items if i["order_id"] == order_id), key=lambda i: i["sku"])
        return Order(
            **order,
            created_at=NOW,
            updated_at=NOW,
            items=[
                OrderLine(
                    sku=i["sku"],
                    name=self.products[i["sku"]].name,
                    quantity=i["quantity"],
                    unit_price=i["unit_price"],
                )
                for i in lines
            ],
        )
