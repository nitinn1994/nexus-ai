"""Seed the demo commerce catalog used by the sample tools (fictional data).

    uv run python -m app.db.seed

Idempotent: existing rows are left unchanged, so stock changed later (e.g. by the agent) is
not reset. Run the migrations first.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core.exceptions import ConfigurationError
from app.db.engine import Database
from app.db.migrate import database_url_from_env
from app.db.models import InventoryRow, OrderItemRow, OrderRow, ProductRow

D = Decimal

PRODUCTS: list[dict[str, Any]] = [
    {
        "sku": "TENT-2P",
        "name": "Trailhead 2-Person Tent",
        "category": "tents",
        "price": D("189.00"),
        "description": "Lightweight 3-season backpacking tent, 1.9 kg, two doors.",
    },
    {
        "sku": "TENT-4P",
        "name": "Basecamp 4-Person Tent",
        "category": "tents",
        "price": D("329.00"),
        "description": "Roomy family camping tent with vestibule and rainfly.",
    },
    {
        "sku": "BAG-0C",
        "name": "Summit Down Sleeping Bag 0C",
        "category": "sleeping",
        "price": D("249.50"),
        "description": "800-fill down sleeping bag rated to 0 °C.",
    },
    {
        "sku": "BAG-10C",
        "name": "Valley Synthetic Sleeping Bag 10C",
        "category": "sleeping",
        "price": D("89.99"),
        "description": "Synthetic insulation, warm when damp, rated to 10 °C.",
    },
    {
        "sku": "PAD-AIR",
        "name": "Cloudrest Inflatable Sleeping Pad",
        "category": "sleeping",
        "price": D("119.00"),
        "description": "Insulated air pad, R-value 4.2, packs small.",
    },
    {
        "sku": "PACK-45",
        "name": "Ridgeline 45L Backpack",
        "category": "packs",
        "price": D("159.00"),
        "description": "Ventilated back panel, rain cover included.",
    },
    {
        "sku": "PACK-20",
        "name": "Daytripper 20L Daypack",
        "category": "packs",
        "price": D("59.00"),
        "description": "Light daypack with hydration sleeve.",
    },
    {
        "sku": "STOVE-CAN",
        "name": "Pocket Canister Stove",
        "category": "cooking",
        "price": D("39.95"),
        "description": "Compact gas stove, boils 1 L in about 4 minutes.",
    },
    {
        "sku": "POT-TI",
        "name": "Titanium Cook Pot 750ml",
        "category": "cooking",
        "price": D("34.00"),
        "description": "Ultralight titanium pot with lid.",
    },
    {
        "sku": "LAMP-HD",
        "name": "Beacon 400 Headlamp",
        "category": "lighting",
        "price": D("44.00"),
        "description": "400 lumen rechargeable headlamp with red light mode.",
    },
    {
        "sku": "FILTER-SQ",
        "name": "Clearflow Water Filter",
        "category": "water",
        "price": D("36.50"),
        "description": "Squeeze water filter, 0.1 micron hollow fiber.",
    },
    {
        "sku": "JACKET-RN",
        "name": "Stormshell Rain Jacket",
        "category": "clothing",
        "price": D("139.00"),
        "description": "Waterproof breathable 2.5-layer shell.",
    },
]

INVENTORY: list[dict[str, Any]] = [
    {"sku": sku, "warehouse": wh, "quantity": qty}
    for sku, stock in {
        "TENT-2P": {"east": 14, "west": 3},
        "TENT-4P": {"east": 0, "west": 6},
        "BAG-0C": {"east": 5, "west": 0},
        "BAG-10C": {"east": 22, "west": 17},
        "PAD-AIR": {"east": 9, "west": 11},
        "PACK-45": {"east": 7, "west": 2},
        "PACK-20": {"east": 30, "west": 25},
        "STOVE-CAN": {"east": 0, "west": 0},
        "POT-TI": {"east": 12, "west": 8},
        "LAMP-HD": {"east": 40, "west": 33},
        "FILTER-SQ": {"east": 4, "west": 15},
        "JACKET-RN": {"east": 6, "west": 1},
    }.items()
    for wh, qty in stock.items()
]

ORDERS: list[dict[str, Any]] = [
    {"id": "ORD-1001", "status": "delivered", "carrier": "ParcelCo", "tracking_number": "PC123456"},
    {"id": "ORD-1002", "status": "shipped", "carrier": "ParcelCo", "tracking_number": "PC123789"},
    {"id": "ORD-1003", "status": "processing", "carrier": None, "tracking_number": None},
    {"id": "ORD-1004", "status": "cancelled", "carrier": None, "tracking_number": None},
]

ORDER_ITEMS: list[dict[str, Any]] = [
    {"order_id": "ORD-1001", "sku": "TENT-2P", "quantity": 1, "unit_price": D("189.00")},
    {"order_id": "ORD-1001", "sku": "PAD-AIR", "quantity": 2, "unit_price": D("119.00")},
    {"order_id": "ORD-1002", "sku": "PACK-45", "quantity": 1, "unit_price": D("149.00")},
    {"order_id": "ORD-1003", "sku": "LAMP-HD", "quantity": 3, "unit_price": D("44.00")},
    {"order_id": "ORD-1003", "sku": "FILTER-SQ", "quantity": 1, "unit_price": D("36.50")},
    {"order_id": "ORD-1004", "sku": "BAG-0C", "quantity": 1, "unit_price": D("249.50")},
]


async def seed(conn: AsyncConnection) -> None:
    for model, rows in (
        (ProductRow, PRODUCTS),
        (InventoryRow, INVENTORY),
        (OrderRow, ORDERS),
        (OrderItemRow, ORDER_ITEMS),
    ):
        await conn.execute(insert(model).values(rows).on_conflict_do_nothing())


async def _main() -> None:
    db = Database(database_url_from_env())
    try:
        async with db.engine.begin() as conn:
            await seed(conn)
    finally:
        await db.aclose()


def main() -> int:
    try:
        asyncio.run(_main())
    except ConfigurationError as exc:
        print(f"error: {exc.message}")
        return 2
    print(f"seed: {len(PRODUCTS)} products, {len(ORDERS)} orders (existing rows kept)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
