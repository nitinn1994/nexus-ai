"""PostgreSQL implementation of CatalogRepository."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from sqlalchemy import ColumnElement, and_, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import InventoryRow, OrderItemRow, OrderRow, ProductRow
from app.repositories.catalog import Order, OrderLine, Product, StockLevel
from app.repositories.db_errors import translate_db_errors


class SqlCatalogRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def search_products(
        self,
        query: str,
        *,
        category: str | None = None,
        max_price: Decimal | None = None,
        limit: int = 5,
    ) -> list[Product]:
        haystack = func.concat_ws(" ", ProductRow.name, ProductRow.description, ProductRow.category)
        conditions: list[ColumnElement[bool]] = [
            haystack.ilike(f"%{_escape_like(word)}%", escape="\\") for word in query.split()
        ]
        if category:
            conditions.append(func.lower(ProductRow.category) == category.lower())
        if max_price is not None:
            conditions.append(ProductRow.price <= max_price)
        stmt = select(ProductRow).where(and_(*conditions)).order_by(ProductRow.name).limit(limit)
        async with translate_db_errors(), self._sessions() as session:
            rows = (await session.scalars(stmt)).all()
        return [_product(r) for r in rows]

    async def get_products(self, skus: Sequence[str]) -> dict[str, Product]:
        if not skus:
            return {}
        stmt = select(ProductRow).where(ProductRow.sku.in_(set(skus)))
        async with translate_db_errors(), self._sessions() as session:
            rows = (await session.scalars(stmt)).all()
        return {r.sku: _product(r) for r in rows}

    async def stock(self, sku: str) -> list[StockLevel]:
        stmt = select(InventoryRow).where(InventoryRow.sku == sku).order_by(InventoryRow.warehouse)
        async with translate_db_errors(), self._sessions() as session:
            rows = (await session.scalars(stmt)).all()
        return [StockLevel(warehouse=r.warehouse, quantity=r.quantity) for r in rows]

    async def get_order(self, order_id: str) -> Order | None:
        async with translate_db_errors(), self._sessions() as session:
            order = await session.get(OrderRow, order_id)
            if order is None:
                return None
            lines = (
                await session.execute(
                    select(OrderItemRow, ProductRow.name)
                    .join(ProductRow, ProductRow.sku == OrderItemRow.sku)
                    .where(OrderItemRow.order_id == order_id)
                    .order_by(OrderItemRow.sku)
                )
            ).all()
        return Order(
            id=order.id,
            status=order.status,
            carrier=order.carrier,
            tracking_number=order.tracking_number,
            created_at=order.created_at,
            updated_at=order.updated_at,
            items=[
                OrderLine(sku=i.sku, name=name, quantity=i.quantity, unit_price=i.unit_price)
                for i, name in lines
            ],
        )


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _product(r: ProductRow) -> Product:
    return Product(
        sku=r.sku,
        name=r.name,
        description=r.description,
        category=r.category,
        price=r.price,
        currency=r.currency,
    )
