"""Read access to the demo commerce catalog (products, inventory, orders)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class Product(_Record):
    sku: str
    name: str
    description: str
    category: str
    price: Decimal
    currency: str


class StockLevel(_Record):
    warehouse: str
    quantity: int


class OrderLine(_Record):
    sku: str
    name: str
    quantity: int
    unit_price: Decimal


class Order(_Record):
    id: str
    status: str
    carrier: str | None
    tracking_number: str | None
    created_at: datetime
    updated_at: datetime
    items: list[OrderLine]


class CatalogRepository(Protocol):
    async def search_products(
        self,
        query: str,
        *,
        category: str | None = None,
        max_price: Decimal | None = None,
        limit: int = 5,
    ) -> list[Product]:
        """Products whose name, description or category contain every word of ``query``."""
        ...

    async def get_products(self, skus: Sequence[str]) -> dict[str, Product]: ...

    async def stock(self, sku: str) -> list[StockLevel]:
        """Stock per warehouse (empty if the product has none recorded)."""
        ...

    async def get_order(self, order_id: str) -> Order | None: ...
