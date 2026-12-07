from __future__ import annotations

import json
from typing import Any

import pytest

from app.tools.catalog_tools import catalog_tools
from app.tools.registry import Tool, ToolError
from tests.fakes.memory_catalog import MemoryCatalogRepository


@pytest.fixture
def tools() -> dict[str, Tool[Any]]:
    return {t.name: t for t in catalog_tools(MemoryCatalogRepository())}


async def call(tool: Tool[Any], **args: Any) -> Any:
    return await tool.handler(tool.args_model.model_validate(args))


async def test_search_products(tools: dict[str, Tool[Any]]) -> None:
    out = await call(tools["search_products"], query="tent", max_price=200)
    assert out["count"] == 1
    assert out["results"][0] == {
        "sku": "TENT-2P",
        "name": "Trailhead 2-Person Tent",
        "category": "tents",
        "price": "189.00",
        "currency": "USD",
        "description": "Lightweight 3-season backpacking tent, 1.9 kg, two doors.",
    }
    json.dumps(out)  # serializable as is


async def test_check_inventory(tools: dict[str, Tool[Any]]) -> None:
    out = await call(tools["check_inventory"], sku=" tent-4p ")
    assert out == {
        "sku": "TENT-4P",
        "name": "Basecamp 4-Person Tent",
        "in_stock": True,
        "total_available": 6,
        "warehouses": [{"warehouse": "east", "quantity": 0}, {"warehouse": "west", "quantity": 6}],
    }
    out = await call(tools["check_inventory"], sku="STOVE-CAN")
    assert out["in_stock"] is False and out["total_available"] == 0
    with pytest.raises(ToolError, match="No product with SKU 'NOPE'"):
        await call(tools["check_inventory"], sku="nope")


async def test_get_order_status(tools: dict[str, Tool[Any]]) -> None:
    out = await call(tools["get_order_status"], order_id="ORD-1002")
    assert (out["status"], out["carrier"], out["tracking_number"]) == (
        "shipped",
        "ParcelCo",
        "PC123789",
    )
    assert out["items"] == [
        {"sku": "PACK-45", "name": "Ridgeline 45L Backpack", "quantity": 1, "unit_price": "149.00"}
    ]
    with pytest.raises(ToolError, match="No order"):
        await call(tools["get_order_status"], order_id="ORD-9999")


def test_order_id_format_is_validated(tools: dict[str, Tool[Any]]) -> None:
    with pytest.raises(ValueError, match="pattern"):
        tools["get_order_status"].args_model.model_validate({"order_id": "1002"})


async def test_calculate_total_is_exact(tools: dict[str, Tool[Any]]) -> None:
    out = await call(
        tools["calculate_total"],
        items=[
            {"sku": "BAG-10C", "quantity": 3},
            {"sku": "FILTER-SQ", "quantity": 1},
            {"sku": "bag-10c", "quantity": 1},  # merged with the first line
        ],
        tax_rate_percent=8.875,
    )
    assert out["lines"] == [
        {
            "sku": "BAG-10C",
            "name": "Valley Synthetic Sleeping Bag 10C",
            "quantity": 4,
            "unit_price": "89.99",
            "line_total": "359.96",
        },
        {
            "sku": "FILTER-SQ",
            "name": "Clearflow Water Filter",
            "quantity": 1,
            "unit_price": "36.50",
            "line_total": "36.50",
        },
    ]
    # 396.46 * 8.875% = 35.186... -> 35.19 (half up)
    assert (out["subtotal"], out["tax"], out["total"]) == ("396.46", "35.19", "431.65")
    assert out["currency"] == "USD"


async def test_calculate_total_without_tax(tools: dict[str, Tool[Any]]) -> None:
    out = await call(tools["calculate_total"], items=[{"sku": "POT-TI", "quantity": 2}])
    assert (out["subtotal"], out["tax"], out["total"]) == ("68.00", "0.00", "68.00")


async def test_calculate_total_unknown_sku(tools: dict[str, Tool[Any]]) -> None:
    with pytest.raises(ToolError, match="Unknown SKU\\(s\\): GHOST, NOPE"):
        await call(
            tools["calculate_total"],
            items=[{"sku": "nope", "quantity": 1}, {"sku": "ghost", "quantity": 1}],
        )


def test_tool_schemas_are_portable(tools: dict[str, Tool[Any]]) -> None:
    for tool in tools.values():
        text = json.dumps(tool.spec().parameters)
        assert "$ref" not in text and "$defs" not in text and "anyOf" not in text, tool.name
        assert tool.spec().parameters["type"] == "object"
        assert tool.sensitive is False
    items = tools["calculate_total"].spec().parameters["properties"]["items"]
    assert items["items"]["properties"]["quantity"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 1000,
    }
    assert items["items"]["required"] == ["sku", "quantity"]
