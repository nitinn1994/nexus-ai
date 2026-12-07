"""Sample read-only tools over the demo commerce catalog.

Results are real database reads (or exact Decimal arithmetic for totals), so the model never
has to guess prices or stock. Order lookup is NOT scoped to a customer: that is acceptable for
fictional demo data only; a real deployment must authorize order access per caller.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, Field

from app.repositories.catalog import CatalogRepository, Product
from app.tools.registry import Tool, ToolArgs, ToolError

CENT = Decimal("0.01")


class SearchProductsArgs(ToolArgs):
    query: str = Field(
        min_length=1, max_length=100, description="Words to look for, e.g. 'down sleeping bag'"
    )
    category: str | None = Field(
        default=None,
        max_length=64,
        description="Only this category: tents, sleeping, packs, cooking, lighting, water, "
        "clothing",
    )
    max_price: float | None = Field(default=None, gt=0, description="Highest unit price")
    limit: int = Field(default=5, ge=1, le=20, description="Maximum number of results")


class CheckInventoryArgs(ToolArgs):
    sku: str = Field(min_length=1, max_length=32, description="Product SKU, e.g. 'TENT-2P'")


class OrderStatusArgs(ToolArgs):
    order_id: str = Field(
        pattern=r"^ORD-\d{4,10}$", description="Order id in the form ORD-<digits>, e.g. ORD-1002"
    )


class LineItem(BaseModel):
    sku: str = Field(min_length=1, max_length=32)
    quantity: int = Field(ge=1, le=1000)


class CalculateTotalArgs(ToolArgs):
    items: list[LineItem] = Field(min_length=1, max_length=50, description="Products and counts")
    tax_rate_percent: float = Field(
        default=0, ge=0, le=30, description="Sales tax rate in percent, if the user gave one"
    )


def _product(p: Product) -> dict[str, Any]:
    return {
        "sku": p.sku,
        "name": p.name,
        "category": p.category,
        "price": str(p.price),
        "currency": p.currency,
        "description": p.description,
    }


def catalog_tools(catalog: CatalogRepository) -> list[Tool[Any]]:
    async def search_products(args: SearchProductsArgs) -> dict[str, Any]:
        found = await catalog.search_products(
            args.query,
            category=args.category,
            max_price=Decimal(str(args.max_price)) if args.max_price is not None else None,
            limit=args.limit,
        )
        return {"count": len(found), "results": [_product(p) for p in found]}

    async def check_inventory(args: CheckInventoryArgs) -> dict[str, Any]:
        sku = args.sku.strip().upper()
        product = (await catalog.get_products([sku])).get(sku)
        if product is None:
            raise ToolError(f"No product with SKU '{sku}'. Use search_products to find SKUs.")
        levels = await catalog.stock(sku)
        total = sum(level.quantity for level in levels)
        return {
            "sku": sku,
            "name": product.name,
            "in_stock": total > 0,
            "total_available": total,
            "warehouses": [{"warehouse": lv.warehouse, "quantity": lv.quantity} for lv in levels],
        }

    async def get_order_status(args: OrderStatusArgs) -> dict[str, Any]:
        order = await catalog.get_order(args.order_id)
        if order is None:
            raise ToolError(f"No order with id '{args.order_id}'.")
        return {
            "order_id": order.id,
            "status": order.status,
            "carrier": order.carrier,
            "tracking_number": order.tracking_number,
            "last_updated": order.updated_at.isoformat(),
            "items": [
                {
                    "sku": i.sku,
                    "name": i.name,
                    "quantity": i.quantity,
                    "unit_price": str(i.unit_price),
                }
                for i in order.items
            ],
        }

    async def calculate_total(args: CalculateTotalArgs) -> dict[str, Any]:
        quantities: dict[str, int] = {}
        for item in args.items:
            sku = item.sku.strip().upper()
            quantities[sku] = quantities.get(sku, 0) + item.quantity
        products = await catalog.get_products(list(quantities))
        unknown = sorted(set(quantities) - set(products))
        if unknown:
            raise ToolError(f"Unknown SKU(s): {', '.join(unknown)}. Use search_products first.")
        currencies = {p.currency for p in products.values()}
        if len(currencies) > 1:
            raise ToolError("Items are priced in different currencies; total them separately.")
        lines = []
        subtotal = Decimal(0)
        for sku, qty in quantities.items():
            line_total = (products[sku].price * qty).quantize(CENT, ROUND_HALF_UP)
            subtotal += line_total
            lines.append(
                {
                    "sku": sku,
                    "name": products[sku].name,
                    "quantity": qty,
                    "unit_price": str(products[sku].price),
                    "line_total": str(line_total),
                }
            )
        rate = Decimal(str(args.tax_rate_percent))
        tax = (subtotal * rate / 100).quantize(CENT, ROUND_HALF_UP)
        return {
            "currency": currencies.pop(),
            "lines": lines,
            "subtotal": str(subtotal),
            "tax_rate_percent": str(rate),
            "tax": str(tax),
            "total": str(subtotal + tax),
        }

    return [
        Tool(
            name="search_products",
            description="Search the product catalog by keywords, optionally by category and "
            "maximum price. Returns SKUs, names, prices and descriptions.",
            args_model=SearchProductsArgs,
            handler=search_products,
        ),
        Tool(
            name="check_inventory",
            description="Current stock of one product (by SKU) in each warehouse.",
            args_model=CheckInventoryArgs,
            handler=check_inventory,
        ),
        Tool(
            name="get_order_status",
            description="Status, carrier, tracking number and items of an order.",
            args_model=OrderStatusArgs,
            handler=get_order_status,
        ),
        Tool(
            name="calculate_total",
            description="Exact price total for a list of SKUs and quantities using current "
            "catalog prices, with optional sales tax. Use this instead of doing arithmetic.",
            args_model=CalculateTotalArgs,
            handler=calculate_total,
        ),
    ]
