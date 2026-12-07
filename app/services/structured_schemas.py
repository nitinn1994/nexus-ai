"""Named output schemas for ``POST /api/v1/ai/structured``.

Clients choose a schema by name; the model's output is validated against the Pydantic model
on the server. Schemas are code, not client input: providers' strict JSON-schema modes accept
only a subset of JSON Schema, and every schema here is known to fit that subset.

Add a schema by defining a model and registering it in ``SCHEMAS``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.exceptions import NotFoundError


class _Strict(BaseModel):
    # additionalProperties: false, which strict structured-output modes require.
    model_config = ConfigDict(extra="forbid")


class SentimentAnalysis(_Strict):
    """Overall sentiment of a piece of text."""

    sentiment: Literal["positive", "neutral", "negative", "mixed"]
    confidence: float = Field(ge=0, le=1)
    rationale: str


class ProductAttribute(_Strict):
    name: str
    value: str


class ProductExtraction(_Strict):
    """Structured product data extracted from free text (e.g. a listing or an email)."""

    name: str
    brand: str | None
    category: str | None
    price: float | None
    currency: str | None = Field(description="ISO 4217 code, e.g. EUR")
    attributes: list[ProductAttribute]


class TicketTriage(_Strict):
    """Routing decision for a customer support message."""

    category: Literal["order", "billing", "product", "technical", "account", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    summary: str
    needs_human: bool


SCHEMAS: dict[str, type[BaseModel]] = {
    "sentiment_analysis": SentimentAnalysis,
    "product_extraction": ProductExtraction,
    "ticket_triage": TicketTriage,
}


def get_schema(name: str) -> type[BaseModel]:
    try:
        return SCHEMAS[name]
    except KeyError:
        raise NotFoundError(
            f"Unknown output schema '{name}'", details={"available": sorted(SCHEMAS)}
        ) from None


def describe_schemas() -> dict[str, dict[str, object]]:
    return {
        name: {
            "description": (model.__doc__ or "").strip(),
            "json_schema": model.model_json_schema(),
        }
        for name, model in SCHEMAS.items()
    }
